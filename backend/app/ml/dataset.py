"""
Dataset interface and synthetic dataset provider for ML training.

The `DatasetProvider` abstract base class defines a contract that any
data source must satisfy: return a pandas DataFrame with the expected
feature columns and a `shortlisted` target column.

`SyntheticDatasetProvider` is the initial implementation, generating
realistic training data programmatically. To use real data later,
implement a new subclass (e.g. `CSVDatasetProvider`) that reads from
a CSV file or database — the training pipeline in `model.py` accepts
any `DatasetProvider` and never imports the synthetic provider directly.
"""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod

import pandas as pd

from app.ml.feature_engineering import FeatureExtractor

logger = logging.getLogger(__name__)

# Seed for reproducibility of the synthetic dataset
_RANDOM_SEED = 42


class DatasetProvider(ABC):
    """Abstract interface for providing a labeled training dataset.

    Every implementation must return a DataFrame containing:
      - All columns listed in `FeatureExtractor.FEATURE_COLUMNS`
      - A `shortlisted` column (int: 1 = shortlisted, 0 = not shortlisted)
    """

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load and return the training dataset as a DataFrame."""
        raise NotImplementedError


class SyntheticDatasetProvider(DatasetProvider):
    """Generates a synthetic training dataset for candidate shortlisting.

    The target label is derived from a weighted scoring rule that
    approximates real ATS-based shortlisting decisions. This ensures
    the model learns meaningful patterns rather than random noise.

    The rule (not exposed to the model during training):
        score = (
            ats_score * 0.30 +
            skill_match * 0.25 +
            experience_match * 0.15 +
            education_match * 0.10 +
            keyword_match * 0.10 +
            completeness * 0.05 +
            num_projects_bonus +
            num_skills_bonus +
            cert_bonus
        )
        shortlisted = 1 if score >= threshold else 0
    """

    def __init__(self, num_samples: int = 500) -> None:
        self.num_samples = num_samples
        self._rng = random.Random(_RANDOM_SEED)

    def load(self) -> pd.DataFrame:
        logger.info(
            "Generating synthetic training dataset with %d samples",
            self.num_samples,
        )
        rows = [self._generate_row() for _ in range(self.num_samples)]
        df = pd.DataFrame(rows)
        df["shortlisted"] = df.apply(self._compute_label, axis=1)
        logger.info(
            "Generated %d samples (%d shortlisted, %d not shortlisted)",
            len(df),
            int(df["shortlisted"].sum()),
            int((1 - df["shortlisted"]).sum()),
        )
        return df

    def _generate_row(self) -> dict:
        """Generate a single row of feature values."""
        # Base scores — cluster candidates into strong/moderate/weak
        profile = self._rng.choices(
            ["strong", "moderate", "weak"],
            weights=[0.30, 0.40, 0.30],
        )[0]

        if profile == "strong":
            ats_score = self._rng.randint(75, 100)
            skill_match = self._rng.randint(70, 100)
            overall_assessment_score = self._rng.randint(75, 100)
            assessment_skill_average = self._jitter_score(overall_assessment_score, 6)
            assessment_skill_min = max(0, assessment_skill_average - self._rng.randint(0, 12))
            assessment_skill_max = min(100, assessment_skill_average + self._rng.randint(0, 8))
            experience_match = self._rng.randint(70, 100)
            education_match = self._rng.randint(70, 100)
            keyword_match = self._rng.randint(70, 100)
            completeness = self._rng.randint(80, 100)
            num_projects = self._rng.randint(2, 6)
            num_skills = self._rng.randint(8, 20)
            has_certifications = 1 if self._rng.random() < 0.80 else 0
        elif profile == "moderate":
            ats_score = self._rng.randint(50, 79)
            skill_match = self._rng.randint(40, 74)
            overall_assessment_score = self._rng.randint(50, 74)
            assessment_skill_average = self._jitter_score(overall_assessment_score, 10)
            assessment_skill_min = max(0, assessment_skill_average - self._rng.randint(5, 20))
            assessment_skill_max = min(100, assessment_skill_average + self._rng.randint(5, 15))
            experience_match = self._rng.randint(40, 74)
            education_match = self._rng.randint(40, 74)
            keyword_match = self._rng.randint(40, 74)
            completeness = self._rng.randint(60, 85)
            num_projects = self._rng.randint(1, 4)
            num_skills = self._rng.randint(4, 12)
            has_certifications = 1 if self._rng.random() < 0.50 else 0
        else:  # weak
            ats_score = self._rng.randint(15, 54)
            skill_match = self._rng.randint(0, 44)
            overall_assessment_score = self._rng.randint(10, 45)
            assessment_skill_average = self._jitter_score(overall_assessment_score, 12)
            assessment_skill_min = max(0, assessment_skill_average - self._rng.randint(0, 18))
            assessment_skill_max = min(100, assessment_skill_average + self._rng.randint(0, 20))
            experience_match = self._rng.randint(0, 44)
            education_match = self._rng.randint(0, 44)
            keyword_match = self._rng.randint(0, 44)
            completeness = self._rng.randint(30, 65)
            num_projects = self._rng.randint(0, 2)
            num_skills = self._rng.randint(1, 5)
            has_certifications = 1 if self._rng.random() < 0.15 else 0

        return {
            "ats_score": ats_score,
            "skill_match": skill_match,
            "overall_assessment_score": overall_assessment_score,
            "assessment_skill_average": assessment_skill_average,
            "assessment_skill_min": assessment_skill_min,
            "assessment_skill_max": assessment_skill_max,
            "experience_match": experience_match,
            "education_match": education_match,
            "keyword_match": keyword_match,
            "completeness": completeness,
            "num_projects": num_projects,
            "num_skills": num_skills,
            "has_certifications": has_certifications,
        }

    def _compute_label(self, row: dict) -> int:
        """Compute the shortlisting label using a weighted scoring rule."""
        score = (
            row["ats_score"] * 0.25
            + row["skill_match"] * 0.20
            + row["overall_assessment_score"] * 0.15
            + row["assessment_skill_min"] * 0.05
            + row["experience_match"] * 0.15
            + row["education_match"] * 0.10
            + row["keyword_match"] * 0.10
            + row["completeness"] * 0.05
        )

        # Bonuses for projects, skills, certifications
        if row["num_projects"] >= 3:
            score += 5
        if row["num_skills"] >= 10:
            score += 5
        if row["has_certifications"]:
            score += 3

        # Threshold tuned to produce ~40-50% shortlisted rate
        return 1 if score >= 62 else 0

    def _jitter_score(self, base_score: int, spread: int) -> int:
        """Create a nearby synthetic skill-level score for demo training data."""
        return max(0, min(100, base_score + self._rng.randint(-spread, spread)))
