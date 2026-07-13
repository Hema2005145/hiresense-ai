from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import NotFoundError
from app.repositories.job_description_repository import JobDescriptionRepository
from app.repositories.resume_repository import ResumeRepository
from app.schemas.match import MatchScoreResponse
from app.services.job_description_parser import JobDescriptionParser
from app.services.resume_parser import ResumeParser

logger = logging.getLogger(__name__)


class EmbeddingModel(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per text."""


class SentenceTransformerEmbeddingModel:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()


class KeywordEmbeddingModel:
    """Deterministic fallback used when transformer model loading is unavailable."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vocabulary = sorted(
            {
                token
                for text in texts
                for token in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*", text.lower())
            }
        )
        if not vocabulary:
            return [[0.0] for _ in texts]

        index = {token: position for position, token in enumerate(vocabulary)}
        vectors = []
        for text in texts:
            vector = [0.0] * len(vocabulary)
            for token in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*", text.lower()):
                vector[index[token]] += 1.0
            vectors.append(vector)
        return vectors


class MatchingService:
    def __init__(
        self,
        settings: Settings | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.resume_repository = ResumeRepository()
        self.job_description_repository = JobDescriptionRepository()
        self.resume_parser = ResumeParser()
        self.job_description_parser = JobDescriptionParser()
        self.embedding_model = embedding_model or self._load_embedding_model()

    def match_resume_to_job(
        self,
        db: Session,
        *,
        resume_id: UUID,
        job_id: UUID,
    ) -> MatchScoreResponse:
        resume = self.resume_repository.get_by_id(db, resume_id)
        if resume is None:
            raise NotFoundError("Resume not found.", details={"resume_id": str(resume_id)})

        job_description = self.job_description_repository.get_by_id(db, job_id)
        if job_description is None:
            raise NotFoundError(
                "Job description not found.", details={"job_id": str(job_id)}
            )

        resume_data = self.resume_parser.parse(resume.text)
        job_data = self._load_job_description_data(job_description.parsed_json, job_description.text)

        required_skills = self._normalize_list(job_data.get("required_skills"))
        preferred_skills = self._normalize_list(job_data.get("preferred_skills"))
        resume_skills = self._normalize_list(resume_data.get("skills"))
        job_skills = self._dedupe(required_skills + preferred_skills)

        matched_skills, missing_skills, skill_match = self._score_skills(
            resume_skills=resume_skills,
            required_skills=required_skills,
            preferred_skills=preferred_skills,
        )
        experience_match = self._score_experience(
            resume_data.get("experience", ""),
            job_data.get("required_experience", ""),
        )
        education_match = self._score_education(
            resume_data.get("education", ""),
            job_data.get("education_requirements", ""),
        )
        keyword_match = self._score_keywords(
            resume.text,
            self._normalize_list(job_data.get("keywords")) + job_skills,
        )

        overall_score = self._clamp_score(
            (skill_match * 0.4)
            + (experience_match * 0.2)
            + (education_match * 0.15)
            + (keyword_match * 0.25)
        )
        strengths, weaknesses, recommendations = self._build_feedback(
            skill_match=skill_match,
            experience_match=experience_match,
            education_match=education_match,
            keyword_match=keyword_match,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
        )

        logger.info(
            "Calculated match resume=%s job=%s overall=%d",
            resume_id,
            job_id,
            overall_score,
        )

        return MatchScoreResponse(
            overall_score=overall_score,
            skill_match=skill_match,
            experience_match=experience_match,
            education_match=education_match,
            keyword_match=keyword_match,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
        )

    def _load_embedding_model(self) -> EmbeddingModel:
        try:
            return SentenceTransformerEmbeddingModel(self.settings.embedding_model_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Sentence Transformers unavailable; using keyword embedding fallback: %s",
                exc,
            )
            return KeywordEmbeddingModel()

    def _load_job_description_data(self, parsed_json: str, text: str) -> dict[str, Any]:
        try:
            parsed = json.loads(parsed_json)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            logger.warning("Stored job description parsed_json is invalid; reparsing text")
        return self.job_description_parser.parse(text)

    def _score_skills(
        self,
        *,
        resume_skills: list[str],
        required_skills: list[str],
        preferred_skills: list[str],
    ) -> tuple[list[str], list[str], int]:
        weighted_requirements = [(skill, 1.0) for skill in required_skills] + [
            (skill, 0.4) for skill in preferred_skills
        ]
        if not weighted_requirements:
            return [], [], 100

        matched = []
        missing = []
        weighted_total = 0.0
        weighted_score = 0.0

        for job_skill, weight in weighted_requirements:
            best_score = self._best_text_match(job_skill, resume_skills)
            weighted_total += weight
            weighted_score += best_score * weight
            if best_score >= 0.72:
                matched.append(job_skill)
            elif weight >= 1.0:
                missing.append(job_skill)

        return self._dedupe(matched), self._dedupe(missing), self._clamp_score(
            (weighted_score / weighted_total) * 100
        )

    def _score_experience(self, resume_experience: Any, job_experience: Any) -> int:
        resume_text = self._stringify(resume_experience)
        job_text = self._stringify(job_experience)
        if not job_text:
            return 100
        if not resume_text:
            return 0

        semantic_score = self._semantic_similarity(resume_text, job_text) * 100
        resume_years = self._extract_years(resume_text)
        required_years = self._extract_years(job_text)
        years_score = 100 if required_years == 0 else min(100, (resume_years / required_years) * 100)
        return self._clamp_score((semantic_score * 0.65) + (years_score * 0.35))

    def _score_education(self, resume_education: Any, job_education: Any) -> int:
        resume_text = self._stringify(resume_education)
        job_text = self._stringify(job_education)
        if not job_text:
            return 100
        if not resume_text:
            return 0

        semantic_score = self._semantic_similarity(resume_text, job_text) * 100
        resume_level = self._education_level(resume_text)
        required_level = self._education_level(job_text)
        level_score = 100 if resume_level >= required_level else 60 if resume_level else 0
        return self._clamp_score((semantic_score * 0.55) + (level_score * 0.45))

    def _score_keywords(self, resume_text: str, job_keywords: list[str]) -> int:
        keywords = self._dedupe(job_keywords)
        if not keywords:
            return 100

        scores = [self._best_text_match(keyword, [resume_text]) for keyword in keywords]
        return self._clamp_score((sum(scores) / len(scores)) * 100)

    def _best_text_match(self, target: str, candidates: list[str]) -> float:
        if not candidates:
            return 0.0
        target_norm = self._normalize_term(target)
        candidate_norms = [self._normalize_term(candidate) for candidate in candidates]
        if target_norm in candidate_norms:
            return 1.0
        semantic_scores = [
            self._semantic_similarity(target_norm, candidate_norm)
            for candidate_norm in candidate_norms
            if candidate_norm
        ]
        return max(semantic_scores, default=0.0)

    def _semantic_similarity(self, left: str, right: str) -> float:
        if not left or not right:
            return 0.0
        vectors = self.embedding_model.encode([left, right])
        return max(0.0, min(1.0, self._cosine_similarity(vectors[0], vectors[1])))

    def _cosine_similarity(self, left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)

    def _build_feedback(
        self,
        *,
        skill_match: int,
        experience_match: int,
        education_match: int,
        keyword_match: int,
        matched_skills: list[str],
        missing_skills: list[str],
    ) -> tuple[list[str], list[str], list[str]]:
        strengths = []
        weaknesses = []
        recommendations = []

        if skill_match >= 75:
            strengths.append("Strong alignment with required job skills.")
        elif missing_skills:
            weaknesses.append("Some required skills are missing from the resume.")
            recommendations.append(
                "Add evidence for missing skills: " + ", ".join(missing_skills[:5])
            )

        if matched_skills:
            strengths.append("Matched skills: " + ", ".join(matched_skills[:6]))

        if experience_match >= 75:
            strengths.append("Experience section is relevant to the role.")
        else:
            weaknesses.append("Experience alignment is below the target threshold.")
            recommendations.append(
                "Quantify relevant work experience and mirror role responsibilities."
            )

        if education_match >= 75:
            strengths.append("Education appears aligned with the job requirements.")
        else:
            weaknesses.append("Education match is limited or unclear.")
            recommendations.append(
                "Clarify degrees, certifications, or equivalent education."
            )

        if keyword_match < 70:
            weaknesses.append("Resume uses fewer job-description keywords.")
            recommendations.append(
                "Add role-specific keywords naturally where they reflect real experience."
            )

        return self._dedupe(strengths), self._dedupe(weaknesses), self._dedupe(recommendations)

    def _normalize_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [self._stringify(item).strip() for item in value if self._stringify(item).strip()]
        text = self._stringify(value)
        return [part.strip() for part in re.split(r",|\n|;|\|", text) if part.strip()]

    def _stringify(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            return "\n".join(str(item) for item in value)
        return str(value)

    def _normalize_term(self, value: str) -> str:
        return re.sub(r"\s+", " ", value.strip().lower())

    def _extract_years(self, text: str) -> float:
        years = [
            float(match)
            for match in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", text, re.IGNORECASE)
        ]
        return max(years, default=0.0)

    def _education_level(self, text: str) -> int:
        lowered = text.lower()
        if any(term in lowered for term in {"phd", "ph.d", "doctorate"}):
            return 4
        if any(term in lowered for term in {"master", "m.s", "ms ", "mba", "m.tech"}):
            return 3
        if any(term in lowered for term in {"bachelor", "b.s", "bs ", "b.tech", "degree"}):
            return 2
        if any(term in lowered for term in {"diploma", "associate"}):
            return 1
        return 0

    def _dedupe(self, values: list[str]) -> list[str]:
        seen = set()
        unique = []
        for value in values:
            cleaned = value.strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                unique.append(cleaned)
        return unique

    def _clamp_score(self, value: float) -> int:
        return max(0, min(100, round(value)))
