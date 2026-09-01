from __future__ import annotations

import json
import logging
import re
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import NotFoundError
from app.repositories.job_description_repository import JobDescriptionRepository
from app.repositories.resume_repository import ResumeRepository
from app.schemas.ats import ATSAnalysisResponse, ATSScoreBreakdown
from app.services.job_description_parser import JobDescriptionParser
from app.services.matching_service import EmbeddingModel, MatchingService
from app.services.resume_parser import ResumeParser

logger = logging.getLogger(__name__)


class ATSAnalysisService:
    SCORE_WEIGHTS = {
        "skills": 0.25,
        "experience": 0.20,
        "education": 0.12,
        "keywords": 0.18,
        "projects": 0.10,
        "certifications": 0.05,
        "completeness": 0.10,
    }

    def __init__(
        self,
        settings: Settings | None = None,
        matching_service: MatchingService | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.resume_repository = ResumeRepository()
        self.job_description_repository = JobDescriptionRepository()
        self.resume_parser = ResumeParser()
        self.job_description_parser = JobDescriptionParser()
        self.matching_service = matching_service or MatchingService(
            settings=self.settings,
            embedding_model=embedding_model,
        )

    def analyze(
        self,
        db: Session,
        *,
        resume_id: UUID,
        job_id: UUID,
    ) -> ATSAnalysisResponse:
        resume = self.resume_repository.get_by_id(db, resume_id)
        if resume is None:
            raise NotFoundError("Resume not found.", details={"resume_id": str(resume_id)})

        job_description = self.job_description_repository.get_by_id(db, job_id)
        if job_description is None:
            raise NotFoundError(
                "Job description not found.", details={"job_id": str(job_id)}
            )

        resume_data = self.resume_parser.parse(resume.text)
        job_data = self._load_job_description_data(
            job_description.parsed_json,
            job_description.text,
        )
        match = self.matching_service.match_resume_to_job(
            db,
            resume_id=resume_id,
            job_id=job_id,
        )

        breakdown = ATSScoreBreakdown(
            skills=match.skill_match,
            experience=match.experience_match,
            education=match.education_match,
            keywords=match.keyword_match,
            projects=self._score_projects(resume_data, job_data),
            certifications=self._score_certifications(resume_data),
            completeness=self._score_completeness(resume_data),
        )
        ats_score = self._score_ats(breakdown)
        strengths, weaknesses, recommendations = self._build_feedback(
            breakdown=breakdown,
            missing_skills=match.missing_skills,
            missing_keywords=match.missing_keywords,
            resume_data=resume_data,
        )
        confidence = self._score_confidence(ats_score, breakdown.completeness)
        hiring_recommendation = self._hiring_recommendation(ats_score)

        logger.info(
            "Calculated ATS analysis resume=%s job=%s score=%d recommendation=%s",
            resume_id,
            job_id,
            ats_score,
            hiring_recommendation,
        )

        return ATSAnalysisResponse(
            ats_score=ats_score,
            grade=self._grade(ats_score),
            confidence=confidence,
            hiring_recommendation=hiring_recommendation,
            score_breakdown=breakdown,
            missing_skills=match.missing_skills,
            missing_keywords=match.missing_keywords,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
        )

    def _load_job_description_data(self, parsed_json: str, text: str) -> dict[str, Any]:
        """Load job description parsed data; if the stored parsed_json is
        present but lacks skill information, reparse the raw text to avoid
        using stale data.
        """
        try:
            parsed = json.loads(parsed_json)
            if isinstance(parsed, dict):
                required = parsed.get("required_skills")
                preferred = parsed.get("preferred_skills")
                if (not required or len(required) == 0) and (not preferred or len(preferred) == 0):
                    logger.info("Stored job description parsed_json has empty skills; reparsing raw text")
                    return self.job_description_parser.parse(text)
                return parsed
        except json.JSONDecodeError:
            logger.warning("Stored job description parsed_json is invalid; reparsing text")
        return self.job_description_parser.parse(text)

    def _score_projects(self, resume_data: dict[str, Any], job_data: dict[str, Any]) -> int:
        projects = self._stringify(resume_data.get("projects"))
        if not projects:
            return 0

        score = 65
        if len(re.findall(r"\b[A-Za-z][A-Za-z0-9+#.-]*\b", projects)) >= 12:
            score += 15
        if re.search(r"\b\d+(?:\.\d+)?%?\b", projects):
            score += 10

        job_terms = self._normalize_list(job_data.get("keywords")) + self._normalize_list(
            job_data.get("required_skills")
        )
        if job_terms and any(term.lower() in projects.lower() for term in job_terms):
            score += 10

        return self._clamp_score(score)

    def _score_certifications(self, resume_data: dict[str, Any]) -> int:
        certifications = self._stringify(resume_data.get("certifications"))
        if not certifications:
            return 60
        if re.search(r"\b(certified|certification|certificate|license)\b", certifications, re.IGNORECASE):
            return 100
        return 85

    def _score_completeness(self, resume_data: dict[str, Any]) -> int:
        weighted_fields = {
            "name": 0.08,
            "email": 0.08,
            "phone_number": 0.06,
            "skills": 0.22,
            "education": 0.14,
            "experience": 0.22,
            "projects": 0.12,
            "certifications": 0.08,
        }
        score = 0.0
        for field, weight in weighted_fields.items():
            if self._has_value(resume_data.get(field)):
                score += weight * 100
        return self._clamp_score(score)

    def _score_ats(self, breakdown: ATSScoreBreakdown) -> int:
        raw_score = sum(
            getattr(breakdown, field) * weight
            for field, weight in self.SCORE_WEIGHTS.items()
        )
        return self._clamp_score(raw_score)

    def _score_confidence(self, ats_score: int, completeness: int) -> int:
        return self._clamp_score((ats_score * 0.70) + (completeness * 0.30))

    def _grade(self, score: int) -> str:
        if score >= 90:
            return "A+"
        if score >= 80:
            return "A"
        if score >= 70:
            return "B"
        if score >= 60:
            return "C"
        return "D"

    def _hiring_recommendation(self, score: int) -> str:
        if score >= 90:
            return "Strongly Recommended"
        if score >= 78:
            return "Recommended"
        if score >= 60:
            return "Consider"
        return "Not Recommended"

    def _build_feedback(
        self,
        *,
        breakdown: ATSScoreBreakdown,
        missing_skills: list[str],
        missing_keywords: list[str],
        resume_data: dict[str, Any],
    ) -> tuple[list[str], list[str], list[str]]:
        strengths = []
        weaknesses = []
        recommendations = []

        if breakdown.skills >= 80:
            strengths.append("Resume skills are well aligned with the job description.")
        elif missing_skills:
            weaknesses.append("Important job skills are missing from the resume.")
            recommendations.append("Add missing skills where they reflect real experience.")

        if breakdown.experience >= 80:
            strengths.append("Experience section aligns with role expectations.")
        else:
            weaknesses.append("Experience section needs stronger role alignment.")
            recommendations.append("Add measurable achievements and role-specific impact.")

        if breakdown.keywords < 75 and missing_keywords:
            weaknesses.append("Resume is missing ATS keywords from the job description.")
            recommendations.append("Use more role-specific keywords naturally.")
        elif breakdown.keywords >= 80:
            strengths.append("Resume includes strong job-description keyword coverage.")

        if breakdown.projects < 70:
            weaknesses.append("Project descriptions are limited or missing.")
            recommendations.append("Improve project descriptions with tools, scope, and outcomes.")
        else:
            strengths.append("Projects provide useful evidence of hands-on work.")

        if breakdown.certifications < 75:
            recommendations.append("Add relevant certifications or training if available.")

        if breakdown.completeness < 85:
            weaknesses.append("Resume completeness can be improved.")
            recommendations.append("Improve resume completeness across contact, skills, education, experience, projects, and certifications.")

        if self._has_value(resume_data.get("projects")) and not re.search(
            r"\b\d+(?:\.\d+)?%?\b",
            self._stringify(resume_data.get("projects")),
        ):
            recommendations.append("Add measurable achievements to project descriptions.")

        return (
            self._dedupe(strengths),
            self._dedupe(weaknesses),
            self._dedupe(recommendations),
        )

    def _normalize_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [
            part.strip()
            for part in re.split(r",|\n|;|\|", self._stringify(value))
            if part.strip()
        ]

    def _has_value(self, value: Any) -> bool:
        if isinstance(value, list):
            return any(str(item).strip() for item in value)
        return bool(self._stringify(value).strip())

    def _stringify(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            return "\n".join(str(item) for item in value)
        return str(value)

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
