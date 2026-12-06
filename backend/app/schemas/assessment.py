from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class AssessmentQuestion(BaseModel):
    id: str
    skill: str
    question: str
    options: list[str]
    difficulty: str


class AssessmentQuestionsResponse(BaseModel):
    job_id: str
    resume_id: str | None = None
    target_skills: list[str]
    total_questions: int
    questions: list[AssessmentQuestion]


class AssessmentAnswerSubmission(BaseModel):
    job_id: str
    resume_id: str
    answers: dict[str, str] = Field(
        description="Map of question_id to candidate's chosen answer text"
    )


class SkillScoreDetail(BaseModel):
    correct: int
    total: int
    percentage: float


class QuestionEvaluationItem(BaseModel):
    question_id: str
    skill: str
    question: str
    chosen_answer: str
    correct_answer: str
    is_correct: bool


class AssessmentEvaluationResponse(BaseModel):
    overall_score: float = Field(ge=0.0, le=100.0, description="Overall percentage score")
    total_questions: int
    correct_answers: int
    skill_scores: dict[str, SkillScoreDetail]
    evaluations: list[QuestionEvaluationItem]

