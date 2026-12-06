from __future__ import annotations

import json
import logging
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, ValidationFailedError
from app.data.question_bank import QUESTION_BANK, QUESTION_BY_ID, SKILL_TO_QUESTIONS
from app.models.job_description import JobDescription
from app.models.resume import Resume
from app.schemas.assessment import (
    AssessmentEvaluationResponse,
    AssessmentQuestion,
    AssessmentQuestionsResponse,
    QuestionEvaluationItem,
    SkillScoreDetail,
)

logger = logging.getLogger(__name__)

# Map skill variations to standard canonical skills in question bank
SKILL_ALIASES: dict[str, str] = {
    "c++": "c++",
    "cpp": "c++",
    "dsa": "dsa",
    "data structures": "dsa",
    "algorithms": "dsa",
    "data structures and algorithms": "dsa",
    "oops": "oops",
    "oop": "oops",
    "object oriented programming": "oops",
    "python": "python",
    "sql": "sql",
    "fastapi": "fastapi",
    "computer networks": "computer networks",
    "networking": "computer networks",
    "networks": "computer networks",
    "tcp/ip": "tcp/ip",
    "tcp": "tcp/ip",
    "linux": "linux",
    "machine learning": "machine learning",
    "ml": "machine learning",
    "statistics": "statistics",
    "stats": "statistics",
}


def normalize_skill(skill_name: str) -> str:
    cleaned = skill_name.strip().lower()
    return SKILL_ALIASES.get(cleaned, cleaned)


class AssessmentService:
    def get_questions_for_assessment(
        self,
        db: Session,
        job_id: str | UUID,
        resume_id: str | UUID | None = None,
        max_per_skill: int = 2,
    ) -> AssessmentQuestionsResponse:
        """Selects assessment questions tailored to the JD's required skills."""
        job_uuid = UUID(str(job_id))
        jd = db.get(JobDescription, job_uuid)
        if jd is None:
            raise NotFoundError("Job description not found.", details={"job_id": str(job_id)})

        # Extract JD skills
        target_skills: list[str] = []
        try:
            parsed = json.loads(jd.parsed_json) if jd.parsed_json else {}
            target_skills.extend(parsed.get("required_skills", []))
        except Exception:
            logger.warning("Failed to parse JD JSON for %s", job_id)

        # Fallback to scanning text if required_skills was empty
        if not target_skills and jd.text:
            text_lower = jd.text.lower()
            for alias, canonical in SKILL_ALIASES.items():
                if alias in text_lower and canonical not in [s.lower() for s in target_skills]:
                    target_skills.append(canonical)

        # Ensure we have target skills
        if not target_skills:
            target_skills = ["Python", "SQL", "DSA"]

        selected_questions: list[AssessmentQuestion] = []
        matched_canonical_skills: set[str] = set()

        for skill in target_skills:
            canon = normalize_skill(skill)
            q_list = SKILL_TO_QUESTIONS.get(canon, [])
            if not q_list:
                # Try prefix/substring match
                for bank_skill, bank_q in SKILL_TO_QUESTIONS.items():
                    if bank_skill in canon or canon in bank_skill:
                        q_list = bank_q
                        canon = bank_skill
                        break

            if q_list:
                matched_canonical_skills.add(skill)
                # Take up to max_per_skill questions
                for q in q_list[:max_per_skill]:
                    # Prevent duplicates
                    if not any(sq.id == q["id"] for sq in selected_questions):
                        selected_questions.append(
                            AssessmentQuestion(
                                id=q["id"],
                                skill=q["skill"],
                                question=q["question"],
                                options=list(q["options"]),
                                difficulty=q["difficulty"],
                            )
                        )

        # If no questions found, provide default core questions
        if not selected_questions:
            for skill_name in ["Python", "DSA"]:
                for q in SKILL_TO_QUESTIONS.get(skill_name.lower(), [])[:max_per_skill]:
                    selected_questions.append(
                        AssessmentQuestion(
                            id=q["id"],
                            skill=q["skill"],
                            question=q["question"],
                            options=list(q["options"]),
                            difficulty=q["difficulty"],
                        )
                    )

        return AssessmentQuestionsResponse(
            job_id=str(job_id),
            resume_id=str(resume_id) if resume_id else None,
            target_skills=list(matched_canonical_skills) or target_skills,
            total_questions=len(selected_questions),
            questions=selected_questions,
        )

    def evaluate(self, answers: dict[str, str]) -> AssessmentEvaluationResponse:
        """Evaluates candidate answers deterministically against the question bank."""
        if not answers:
            raise ValidationFailedError("No answers were provided for evaluation.")

        correct_count = 0
        total_count = len(answers)
        skill_stats: dict[str, dict[str, int]] = {}
        evaluations: list[QuestionEvaluationItem] = []

        for q_id, chosen_answer in answers.items():
            q_data = QUESTION_BY_ID.get(q_id)
            if not q_data:
                continue

            skill = q_data["skill"]
            correct_ans = q_data["correct_answer"]
            is_correct = (chosen_answer.strip().lower() == correct_ans.strip().lower())

            if is_correct:
                correct_count += 1

            if skill not in skill_stats:
                skill_stats[skill] = {"correct": 0, "total": 0}
            skill_stats[skill]["total"] += 1
            if is_correct:
                skill_stats[skill]["correct"] += 1

            evaluations.append(
                QuestionEvaluationItem(
                    question_id=q_id,
                    skill=skill,
                    question=q_data["question"],
                    chosen_answer=chosen_answer,
                    correct_answer=correct_ans,
                    is_correct=is_correct,
                )
            )

        overall_score = round((correct_count / total_count * 100.0), 1) if total_count > 0 else 0.0

        skill_scores: dict[str, SkillScoreDetail] = {}
        for skill, stats in skill_stats.items():
            pct = round((stats["correct"] / stats["total"] * 100.0), 1) if stats["total"] > 0 else 0.0
            skill_scores[skill] = SkillScoreDetail(
                correct=stats["correct"],
                total=stats["total"],
                percentage=pct,
            )

        return AssessmentEvaluationResponse(
            overall_score=overall_score,
            total_questions=total_count,
            correct_answers=correct_count,
            skill_scores=skill_scores,
            evaluations=evaluations,
        )

