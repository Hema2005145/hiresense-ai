from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.routes import predictions as prediction_routes
from app.core.exceptions import ModelNotTrainedError, ValidationFailedError
from app.ml import model_comparison
from app.ml.dataset import DatasetProvider, SyntheticDatasetProvider
from app.ml.explainability import explain_candidate, save_shap_background
from app.ml.feature_engineering import FeatureExtractor
from app.ml.model_comparison import MODEL_NAMES, train_and_evaluate_models
from app.schemas.prediction import PredictionRequest
from app.services.prediction_service import PredictionService


@pytest.fixture
def comparison_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(model_comparison, "ARTIFACT_DIR", tmp_path)
    train_and_evaluate_models(
        SyntheticDatasetProvider(num_samples=100),
        artifact_dir=tmp_path,
        search_iterations=1,
        generate_plots=False,
        generate_shap=False,
    )
    return tmp_path


def test_training_saves_five_models_with_shared_metrics(comparison_artifacts: Path) -> None:
    report = json.loads((comparison_artifacts / "results.json").read_text())

    assert tuple(report["models"]) == MODEL_NAMES
    assert report["experiment"]["train_samples"] == 80
    assert report["experiment"]["test_samples"] == 20
    assert report["experiment"]["n_features"] == 13
    assert "SyntheticDatasetProvider" == report["experiment"]["dataset_provider"]
    assert report["experiment"]["synthetic_data_limitation"]

    for model_name, metrics in report["models"].items():
        assert metrics["test_samples"] == 20
        assert len(metrics["confusion_matrix"]) == 2
        assert all(
            isinstance(value, int)
            for row in metrics["confusion_matrix"]
            for value in row
        )
        assert 0.0 <= metrics["brier_score"] <= 1.0
        assert {"accuracy", "precision", "recall", "f1", "roc_auc"} <= set(
            metrics["cross_validation"]
        )
        assert (comparison_artifacts / metrics["model_file"]).is_file()
        assert (comparison_artifacts / metrics["preprocessor_file"]).is_file()

    svm = joblib.load(comparison_artifacts / "models" / "svm.joblib")
    assert svm.named_steps["classifier"].probability is True
    assert "scaler" in svm.named_steps
    assert (comparison_artifacts / "comparison.csv").is_file()


def test_training_imputes_missing_values_with_training_pipeline(tmp_path: Path) -> None:
    class MissingValueProvider(DatasetProvider):
        def load(self):
            dataset = SyntheticDatasetProvider(num_samples=100).load()
            dataset.loc[dataset.index[:3], "ats_score"] = np.nan
            return dataset

    report = train_and_evaluate_models(
        MissingValueProvider(),
        artifact_dir=tmp_path,
        search_iterations=1,
        generate_plots=False,
        generate_shap=False,
    )
    model = joblib.load(tmp_path / "models" / "random_forest.joblib")
    assert report["models"]["random_forest"]["test_samples"] == 20
    assert np.isfinite(model.predict_proba(
        SyntheticDatasetProvider(num_samples=2).load()[FeatureExtractor.FEATURE_COLUMNS]
    )).all()


def test_prediction_service_selects_model_and_returns_metrics(
    comparison_artifacts: Path,
) -> None:
    service = PredictionService()
    response = service.predict(
        {
            "projects": "A\nB",
            "skills": ["Python", "SQL"],
            "certifications": "AWS",
        },
        {"ats_score": 80, "score_breakdown": {"skills": 75}},
        model_name="svm",
    )

    assert response.model_name == "svm"
    assert 0.0 <= response.probability <= 1.0
    assert response.model_metrics["test_samples"] == 20


def test_legacy_random_forest_can_return_its_own_shap_explanation() -> None:
    response = PredictionService().predict(
        {
            "projects": "A\nB",
            "skills": ["Python", "SQL"],
            "certifications": "AWS",
        },
        {"ats_score": 80, "score_breakdown": {"skills": 75}},
        include_explanation=True,
    )

    assert response.model_name == "random_forest"
    assert response.explanation is not None
    assert response.explanation.method == "TreeSHAP"
    assert response.explanation.final_output == pytest.approx(response.probability, abs=1e-5)
    assert response.explanation.waterfall_plot.startswith("data:image/png;base64,")


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_candidate_shap_explanations_are_model_based(
    model_name: str, tmp_path: Path,
) -> None:
    from app.ml.model_comparison import _pipeline

    data = SyntheticDatasetProvider(num_samples=100).load()
    columns = FeatureExtractor.FEATURE_COLUMNS
    features = data[columns]
    labels = data["shortlisted"]
    pipeline, _ = _pipeline(model_name, 1.0)
    pipeline.fit(features, labels)
    save_shap_background(features.sample(n=10, random_state=42), tmp_path)
    sample = features.iloc[[0]]
    probability = float(pipeline.predict_proba(sample)[0, list(pipeline.classes_).index(1)])

    result = explain_candidate(
        model_name,
        pipeline,
        sample,
        artifact_dir=tmp_path,
        prediction_probability=probability,
    )

    assert result["method"] == ("KernelSHAP" if model_name == "svm" else "TreeSHAP")
    assert result["output_scale"] == "shortlisting probability"
    assert len(result["feature_contributions"]) == 13
    assert result["waterfall_plot"].startswith("data:image/png;base64,")
    assert result["final_output"] == pytest.approx(probability)
    assert result["reconstructed_output"] == pytest.approx(probability, abs=1e-5)
    assert result["reconstruction_error"] <= 1e-5
    assert result["summary"]
    assert all(
        {"feature_value", "feature_name", "feature_label", "shap_value"} <= set(item)
        and item["direction"] in {
            "supports_shortlisting", "reduces_shortlisting", "neutral",
        }
        for item in result["feature_contributions"]
    )


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_different_candidates_receive_distinct_explanations(
    model_name: str, tmp_path: Path,
) -> None:
    from app.ml.model_comparison import _pipeline

    data = SyntheticDatasetProvider(num_samples=100).load()
    columns = FeatureExtractor.FEATURE_COLUMNS
    features = data[columns]
    labels = data["shortlisted"]
    pipeline, _ = _pipeline(model_name, 1.0)
    pipeline.fit(features, labels)
    background = features.sample(n=10, random_state=42)
    save_shap_background(background, tmp_path)

    first = features.iloc[[0]]
    second = features.iloc[[-1]]
    first_probability = float(
        pipeline.predict_proba(first)[0, list(pipeline.classes_).index(1)]
    )
    second_probability = float(
        pipeline.predict_proba(second)[0, list(pipeline.classes_).index(1)]
    )
    first_explanation = explain_candidate(
        model_name, pipeline, first, artifact_dir=tmp_path,
        prediction_probability=first_probability,
    )
    second_explanation = explain_candidate(
        model_name, pipeline, second, artifact_dir=tmp_path,
        prediction_probability=second_probability,
    )

    assert first_explanation["feature_contributions"] != second_explanation["feature_contributions"]
    assert first_explanation["waterfall_plot"] != second_explanation["waterfall_plot"]


def test_model_catalog_and_comparison_api(
    comparison_artifacts: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prediction_routes, "ARTIFACT_DIR", comparison_artifacts)
    app = FastAPI()
    app.include_router(prediction_routes.router, prefix="/api/v1")
    client = TestClient(app)

    catalog = client.get("/api/v1/models")
    comparison = client.get("/api/v1/models/comparison")
    export = client.get("/api/v1/models/comparison/export")

    assert catalog.status_code == 200
    assert all(model["available"] for model in catalog.json()["models"])
    assert comparison.status_code == 200
    assert set(comparison.json()["models"]) == set(MODEL_NAMES)
    assert export.status_code == 200
    assert "text/csv" in export.headers["content-type"]


def test_prediction_api_returns_selected_model_and_shap(
    comparison_artifacts: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from app.db.session import get_db
    from app.dependencies import get_settings

    background = SyntheticDatasetProvider(num_samples=30).load()
    save_shap_background(
        background[FeatureExtractor.FEATURE_COLUMNS], comparison_artifacts,
    )
    app = FastAPI()
    app.include_router(prediction_routes.router, prefix="/api/v1")
    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[get_settings] = lambda: object()
    strong_id = "00000000-0000-0000-0000-000000000001"
    weak_id = "00000000-0000-0000-0000-000000000003"

    def get_resume(_db, resume_id):
        return SimpleNamespace(
            text=str(resume_id),
            filename="strong-candidate.pdf" if str(resume_id) == strong_id else "early-candidate.pdf",
        )

    monkeypatch.setattr(
        prediction_routes,
        "ResumeRepository",
        lambda: SimpleNamespace(get_by_id=get_resume),
    )
    monkeypatch.setattr(
        prediction_routes,
        "JobDescriptionRepository",
        lambda: SimpleNamespace(get_by_id=lambda _db, _job_id: object()),
    )
    monkeypatch.setattr(
        prediction_routes,
        "ResumeParser",
        lambda: SimpleNamespace(
            parse=lambda text: (
                {
                    "name": "Alex Strong",
                    "projects": "A\nB\nC\nD",
                    "skills": ["Python", "SQL", "FastAPI", "Docker", "AWS", "Kubernetes"],
                    "certifications": "AWS",
                }
                if text == strong_id
                else {
                    "name": "Jordan Early",
                    "projects": "",
                    "skills": ["Excel"],
                    "certifications": "",
                }
            )
        ),
    )

    def analyze(_db, resume_id, job_id):
        assert job_id is not None
        strong_candidate = str(resume_id) == strong_id
        score = 95 if strong_candidate else 20
        return SimpleNamespace(
            model_dump=lambda: {
                "ats_score": score,
                "score_breakdown": {
                    "skills": score,
                    "experience": score,
                    "education": score,
                    "keywords": score,
                    "completeness": score,
                },
            }
        )

    monkeypatch.setattr(
        prediction_routes,
        "ATSAnalysisService",
        lambda **_kwargs: SimpleNamespace(analyze=analyze),
    )

    client = TestClient(app)
    for model_name in MODEL_NAMES:
        results = []
        for candidate_id in (strong_id, weak_id):
            response = client.post(
                "/api/v1/predict",
                json={
                    "resume_id": candidate_id,
                    "job_id": "00000000-0000-0000-0000-000000000002",
                    "model_name": model_name,
                    "include_explanation": True,
                },
            )
            assert response.status_code == 200, response.text
            results.append(response.json())

        assert results[0]["model_name"] == model_name
        assert results[0]["candidate_id"] == strong_id
        assert results[0]["candidate_name"] == "Alex Strong"
        assert results[0]["model_metrics"]["test_samples"] == 20
        assert results[0]["explanation"]["method"] == (
            "KernelSHAP" if model_name == "svm" else "TreeSHAP"
        )
        assert len(results[0]["explanation"]["feature_contributions"]) == 13
        assert results[0]["explanation"]["waterfall_plot"].startswith(
            "data:image/png;base64,"
        )
        assert results[1]["candidate_id"] == weak_id
        assert results[1]["candidate_name"] == "Jordan Early"
        assert results[0]["explanation"]["feature_contributions"] != (
            results[1]["explanation"]["feature_contributions"]
        )
        assert results[0]["explanation"]["waterfall_plot"] != (
            results[1]["explanation"]["waterfall_plot"]
        )


def test_invalid_prediction_model_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PredictionRequest(
            resume_id="00000000-0000-0000-0000-000000000001",
            job_id="00000000-0000-0000-0000-000000000002",
            model_name="not-a-model",
        )
    assert PredictionRequest(
        resume_id="00000000-0000-0000-0000-000000000001",
        job_id="00000000-0000-0000-0000-000000000002",
    ).include_explanation is True

    service = PredictionService()
    with pytest.raises(ValidationFailedError):
        service.predict(
            {"projects": "", "skills": [], "certifications": ""},
            {"ats_score": 0, "score_breakdown": {}},
            model_name="not-a-model",
        )


def test_missing_comparison_model_has_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_comparison, "ARTIFACT_DIR", tmp_path)
    service = PredictionService()

    with pytest.raises(ModelNotTrainedError, match="is not trained"):
        service.predict(
            {"projects": "", "skills": [], "certifications": ""},
            {"ats_score": 0, "score_breakdown": {}},
            model_name="random_forest",
        )
