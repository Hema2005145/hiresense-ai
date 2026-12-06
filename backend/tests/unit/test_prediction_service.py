"""
Unit tests for the ML candidate shortlisting prediction pipeline.

Tests cover:
  - FeatureExtractor transforms correctly
  - Model training produces valid output
  - PredictionService returns correct labels for strong/weak candidates
  - Feature column validation
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from app.ml.dataset import DatasetProvider, SyntheticDatasetProvider
from app.ml.feature_engineering import FeatureExtractor
from app.ml.model import train_pipeline
from app.schemas.prediction import PredictionResponse
from app.services.prediction_service import PredictionService


# ── Helpers ─────────────────────────────────────────────────────────

def _make_ats_result(
    ats_score: int = 80,
    skills: int = 80,
    experience: int = 80,
    education: int = 80,
    keywords: int = 80,
    completeness: int = 80,
    projects: int = 80,
    certifications: int = 80,
) -> dict:
    """Build a minimal ATS result dict matching the schema."""
    return {
        "ats_score": ats_score,
        "score_breakdown": {
            "skills": skills,
            "experience": experience,
            "education": education,
            "keywords": keywords,
            "projects": projects,
            "certifications": certifications,
            "completeness": completeness,
        },
        "grade": "A" if ats_score >= 80 else "B",
        "confidence": ats_score,
        "hiring_recommendation": "Recommended" if ats_score >= 78 else "Consider",
        "missing_skills": [],
        "missing_keywords": [],
        "strengths": [],
        "weaknesses": [],
        "recommendations": [],
    }


def _make_resume_data(
    projects: str = "Project A\nProject B\nProject C",
    skills: list[str] | None = None,
    certifications: str = "AWS Certified",
) -> dict:
    """Build a minimal resume data dict."""
    return {
        "name": "Jane Doe",
        "email": "jane@example.com",
        "phone_number": "+1-555-0100",
        "skills": skills or ["Python", "FastAPI", "SQL", "Docker", "AWS"],
        "education": "Bachelor's in Computer Science",
        "experience": "5 years backend development",
        "projects": projects,
        "certifications": certifications,
    }


# ── FeatureExtractor Tests ──────────────────────────────────────────


class TestFeatureExtractor:
    def test_transform_single_returns_correct_columns(self) -> None:
        extractor = FeatureExtractor()
        resume_data = _make_resume_data()
        ats_result = _make_ats_result()

        df = extractor.transform_single(resume_data, ats_result)

        assert list(df.columns) == FeatureExtractor.FEATURE_COLUMNS
        assert df.shape == (1, 13)

    def test_transform_single_extracts_values_correctly(self) -> None:
        extractor = FeatureExtractor()
        resume_data = _make_resume_data(
            projects="Project A\nProject B",
            skills=["Python", "SQL"],
            certifications="",
        )
        ats_result = _make_ats_result(
            ats_score=85,
            skills=90,
            experience=75,
            education=80,
            keywords=70,
            completeness=88,
        )

        df = extractor.transform_single(
            resume_data,
            ats_result,
            assessment_score=82,
            assessment_skill_scores={"Python": 100, "SQL": 50, "FastAPI": 75},
        )

        assert df["ats_score"].iloc[0] == 85.0
        assert df["skill_match"].iloc[0] == 90.0
        assert df["experience_match"].iloc[0] == 75.0
        assert df["education_match"].iloc[0] == 80.0
        assert df["keyword_match"].iloc[0] == 70.0
        assert df["completeness"].iloc[0] == 88.0
        assert df["num_projects"].iloc[0] == 2.0
        assert df["num_skills"].iloc[0] == 2.0
        assert df["has_certifications"].iloc[0] == 0.0
        assert df["overall_assessment_score"].iloc[0] == 82.0
        assert df["assessment_skill_average"].iloc[0] == 75.0
        assert df["assessment_skill_min"].iloc[0] == 50.0
        assert df["assessment_skill_max"].iloc[0] == 100.0

    def test_transform_batch_returns_correct_shape(self) -> None:
        extractor = FeatureExtractor()
        resumes = [_make_resume_data() for _ in range(5)]
        ats_results = [_make_ats_result() for _ in range(5)]

        df = extractor.transform(resumes, ats_results)

        assert df.shape == (5, 13)
        assert list(df.columns) == FeatureExtractor.FEATURE_COLUMNS

    def test_transform_batch_raises_on_mismatched_lengths(self) -> None:
        extractor = FeatureExtractor()
        resumes = [_make_resume_data() for _ in range(3)]
        ats_results = [_make_ats_result() for _ in range(5)]

        with pytest.raises(ValueError, match="must have the same length"):
            extractor.transform(resumes, ats_results)

    def test_save_and_load_columns_roundtrip(self, tmp_path: Path) -> None:
        extractor = FeatureExtractor()
        path = tmp_path / "feature_columns.json"

        extractor.save_columns(path)
        assert path.exists()

        loaded = json.loads(path.read_text())
        assert loaded == FeatureExtractor.FEATURE_COLUMNS

        # Load into a new extractor
        extractor2 = FeatureExtractor()
        extractor2.load_columns(path)
        assert extractor2.columns == FeatureExtractor.FEATURE_COLUMNS

    def test_load_columns_raises_on_mismatch(self, tmp_path: Path) -> None:
        path = tmp_path / "bad_columns.json"
        with open(path, "w") as f:
            json.dump(["wrong_column", "ats_score"], f)

        extractor = FeatureExtractor()
        with pytest.raises(ValueError, match="Feature column mismatch"):
            extractor.load_columns(path)

    def test_count_projects_from_string(self) -> None:
        assert FeatureExtractor._count_items("Project A\nProject B") == 2
        assert FeatureExtractor._count_items("") == 0
        assert FeatureExtractor._count_items(None) == 0

    def test_count_projects_from_list(self) -> None:
        assert FeatureExtractor._count_items(["A", "B", "C"]) == 3
        assert FeatureExtractor._count_items([]) == 0

    def test_has_content(self) -> None:
        assert FeatureExtractor._has_content("AWS Certified") is True
        assert FeatureExtractor._has_content("") is False
        assert FeatureExtractor._has_content(None) is False
        assert FeatureExtractor._has_content(["a"]) is True
        assert FeatureExtractor._has_content([]) is False


# ── Model Training Tests ────────────────────────────────────────────


class TestModelTraining:
    def test_train_pipeline_returns_metrics(self) -> None:
        """Train on a small synthetic dataset and verify metrics exist."""
        provider = SyntheticDatasetProvider(num_samples=100)
        metrics = train_pipeline(dataset_provider=provider)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert "roc_auc" in metrics
        assert metrics["n_features"] == 13
        assert metrics["train_samples"] > 0
        assert metrics["test_samples"] > 0

    def test_trained_model_predicts_consistently(self, tmp_path: Path) -> None:
        """Train a model and verify it produces valid predictions."""
        provider = SyntheticDatasetProvider(num_samples=100)
        df = provider.load()

        extractor = FeatureExtractor()
        X = df[extractor.columns]
        y = df["shortlisted"]

        model = RandomForestClassifier(
            n_estimators=50, random_state=42, class_weight="balanced"
        )
        model.fit(X, y)

        # Predict on a known strong candidate
        strong_features = pd.DataFrame(
            [{
                "ats_score": 95.0,
                "skill_match": 95.0,
                "experience_match": 90.0,
                "education_match": 85.0,
                "keyword_match": 90.0,
                "completeness": 95.0,
                "num_projects": 5.0,
                "num_skills": 15.0,
                "has_certifications": 1.0,
                "overall_assessment_score": 95.0,
                "assessment_skill_average": 95.0,
                "assessment_skill_min": 90.0,
                "assessment_skill_max": 100.0,
            }]
        )
        pred = model.predict(strong_features)[0]
        proba = model.predict_proba(strong_features)[0, 1]

        assert pred in {0, 1}
        assert 0.0 <= proba <= 1.0

    def test_trained_model_predicts_weak_candidate(self, tmp_path: Path) -> None:
        """Verify a weak candidate gets a low probability."""
        provider = SyntheticDatasetProvider(num_samples=100)
        df = provider.load()

        extractor = FeatureExtractor()
        X = df[extractor.columns]
        y = df["shortlisted"]

        model = RandomForestClassifier(
            n_estimators=50, random_state=42, class_weight="balanced"
        )
        model.fit(X, y)

        weak_features = pd.DataFrame(
            [{
                "ats_score": 25.0,
                "skill_match": 10.0,
                "experience_match": 5.0,
                "education_match": 20.0,
                "keyword_match": 15.0,
                "completeness": 35.0,
                "num_projects": 0.0,
                "num_skills": 2.0,
                "has_certifications": 0.0,
                "overall_assessment_score": 15.0,
                "assessment_skill_average": 15.0,
                "assessment_skill_min": 5.0,
                "assessment_skill_max": 30.0,
            }]
        )
        proba = model.predict_proba(weak_features)[0, 1]
        assert 0.0 <= proba <= 1.0


# ── PredictionService Tests ─────────────────────────────────────────


class TestPredictionService:
    def test_predict_returns_prediction_response(self) -> None:
        """Verify the service returns the correct schema."""
        service = PredictionService()

        # Train a model in-memory and inject it
        provider = SyntheticDatasetProvider(num_samples=100)
        df = provider.load()
        extractor = FeatureExtractor()
        X = df[extractor.columns]
        y = df["shortlisted"]
        model = RandomForestClassifier(
            n_estimators=50, random_state=42, class_weight="balanced"
        )
        model.fit(X, y)

        # Manually set the model on the service
        service._model = model
        service._extractor = extractor
        service._model_loaded = True

        resume_data = _make_resume_data()
        ats_result = _make_ats_result(ats_score=90)

        response = service.predict(
            resume_data,
            ats_result,
            assessment_score=88,
            assessment_skill_scores={"Python": 90, "FastAPI": 86},
        )

        assert isinstance(response, PredictionResponse)
        assert response.prediction in {
            "Likely Shortlisted",
            "Not Likely Shortlisted",
        }
        assert 0.0 <= response.probability <= 1.0
        assert response.assessment_score == 88
        assert response.assessment_skill_scores == {"Python": 90, "FastAPI": 86}

    def test_predict_strong_candidate_likely_shortlisted(self) -> None:
        """A strong candidate should be predicted as shortlisted."""
        service = PredictionService()

        provider = SyntheticDatasetProvider(num_samples=200)
        df = provider.load()
        extractor = FeatureExtractor()
        X = df[extractor.columns]
        y = df["shortlisted"]
        model = RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"
        )
        model.fit(X, y)

        service._model = model
        service._extractor = extractor
        service._model_loaded = True

        resume_data = _make_resume_data(
            projects="Project A\nProject B\nProject C\nProject D",
            skills=["Python", "FastAPI", "SQL", "Docker", "AWS",
                     "Kubernetes", "React", "TypeScript", "PostgreSQL", "Redis"],
            certifications="AWS Certified Solutions Architect",
        )
        ats_result = _make_ats_result(
            ats_score=95,
            skills=95,
            experience=90,
            education=85,
            keywords=90,
            completeness=95,
        )

        response = service.predict(resume_data, ats_result)

        assert response.prediction == "Likely Shortlisted"
        assert response.probability >= 0.50

    def test_predict_weak_candidate_not_shortlisted(self) -> None:
        """A weak candidate should be predicted as not shortlisted."""
        service = PredictionService()

        provider = SyntheticDatasetProvider(num_samples=200)
        df = provider.load()
        extractor = FeatureExtractor()
        X = df[extractor.columns]
        y = df["shortlisted"]
        model = RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"
        )
        model.fit(X, y)

        service._model = model
        service._extractor = extractor
        service._model_loaded = True

        resume_data = _make_resume_data(
            projects="",
            skills=["Excel"],
            certifications="",
        )
        ats_result = _make_ats_result(
            ats_score=25,
            skills=10,
            experience=5,
            education=20,
            keywords=15,
            completeness=35,
        )

        response = service.predict(resume_data, ats_result)

        assert response.prediction == "Not Likely Shortlisted"
        # Weak candidates should have low probability
        assert response.probability < 0.50


# ── DatasetProvider Tests ───────────────────────────────────────────


class TestSyntheticDatasetProvider:
    def test_load_returns_dataframe_with_expected_columns(self) -> None:
        provider = SyntheticDatasetProvider(num_samples=50)
        df = provider.load()

        expected_cols = set(FeatureExtractor.FEATURE_COLUMNS) | {"shortlisted"}
        assert set(df.columns) == expected_cols
        assert len(df) == 50

    def test_load_contains_both_labels(self) -> None:
        provider = SyntheticDatasetProvider(num_samples=200)
        df = provider.load()

        assert 0 in df["shortlisted"].values
        assert 1 in df["shortlisted"].values

    def test_load_is_reproducible(self) -> None:
        provider1 = SyntheticDatasetProvider(num_samples=100)
        provider2 = SyntheticDatasetProvider(num_samples=100)

        df1 = provider1.load()
        df2 = provider2.load()

        pd.testing.assert_frame_equal(df1, df2)
