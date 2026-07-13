from __future__ import annotations

import logging
import re
from typing import Any

try:
    import spacy
except ImportError:  # pragma: no cover - exercised only when dependency is absent
    spacy = None

logger = logging.getLogger(__name__)


class BlankNlp:
    def __call__(self, text: str) -> Any:
        return []


class ResumeParser:
    """Parse extracted resume text into a structured JSON-like dictionary."""

    def __init__(self) -> None:
        self.nlp = self._load_spacy_model()
        self.skill_keywords = {
            "aws",
            "azure",
            "css",
            "docker",
            "excel",
            "fastapi",
            "flask",
            "git",
            "github",
            "html",
            "java",
            "javascript",
            "kubernetes",
            "linux",
            "machine learning",
            "mongodb",
            "mysql",
            "nlp",
            "node.js",
            "pandas",
            "postgresql",
            "power bi",
            "python",
            "pytorch",
            "react",
            "scikit-learn",
            "sql",
            "sqlalchemy",
            "tensorflow",
            "typescript",
        }
        self.section_aliases = {
            "skills": {
                "skills",
                "technical skills",
                "core skills",
                "key skills",
                "technologies",
                "technical expertise",
            },
            "education": {
                "education",
                "academic background",
                "academics",
                "qualifications",
            },
            "experience": {
                "experience",
                "work experience",
                "professional experience",
                "employment history",
                "internship experience",
            },
            "projects": {
                "projects",
                "academic projects",
                "personal projects",
                "project experience",
            },
            "certifications": {
                "certifications",
                "certificates",
                "licenses",
                "certifications and licenses",
            },
        }

    def parse(self, text: str) -> dict[str, Any]:
        cleaned_text = self._clean_text(text)
        sections = self._detect_sections(cleaned_text)
        logger.info(
            "Parsed resume text into %d detected sections: %s",
            len(sections),
            sorted(sections),
        )

        return {
            "name": self._extract_name(cleaned_text),
            "email": self._extract_email(cleaned_text),
            "phone_number": self._extract_phone_number(cleaned_text),
            "skills": self._extract_skills(cleaned_text, sections),
            "education": self._extract_section_text(sections, "education"),
            "experience": self._extract_section_text(sections, "experience"),
            "projects": self._extract_section_text(sections, "projects"),
            "certifications": self._extract_section_text(sections, "certifications"),
        }

    def _load_spacy_model(self) -> Any:
        if spacy is None:
            logger.warning("spaCy unavailable; using lightweight blank NLP fallback")
            return BlankNlp()
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model 'en_core_web_sm' not available; using blank English model")
            return spacy.blank("en")

    def _clean_text(self, text: str) -> str:
        # Normalize line endings and strip each line while preserving
        # intra-line spacing (e.g. "Jane Doe" should stay on one line).
        lines = [ln.strip() for ln in text.replace("\r", "").splitlines()]
        # Remove empty lines but preserve single-line contents
        cleaned_lines = [ln for ln in lines if ln]
        return "\n".join(cleaned_lines)

    def _detect_sections(self, text: str) -> dict[str, str]:
        sections: dict[str, str] = {}
        current_key: str | None = None
        current_lines: list[str] = []

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            heading, inline_value = self._split_inline_section(stripped)
            if heading:
                if current_key and current_lines:
                    sections[current_key] = "\n".join(current_lines).strip()
                current_key = heading
                current_lines = [inline_value] if inline_value else []
            elif current_key:
                current_lines.append(stripped)

        if current_key and current_lines:
            sections[current_key] = "\n".join(current_lines).strip()

        return sections

    def _split_inline_section(self, line: str) -> tuple[str | None, str]:
        heading = self._normalize_section_heading(line)
        if heading:
            return heading, ""

        match = re.match(r"^([^:]+):\s*(.+)$", line)
        if not match:
            return None, ""

        heading = self._normalize_section_heading(match.group(1))
        if not heading:
            return None, ""
        return heading, match.group(2).strip()

    def _normalize_section_heading(self, line: str) -> str | None:
        normalized = re.sub(r"[:\-–—]+$", "", line.strip().lower())
        normalized = re.sub(r"\s+", " ", normalized)
        if len(normalized.split()) > 4:
            return None

        for canonical, aliases in self.section_aliases.items():
            if normalized in aliases:
                return canonical
        return None

    def _extract_section_text(self, sections: dict[str, str], key: str) -> str:
        # Return the section body as a single string, or empty string.
        return sections.get(key, "")

    def _extract_name(self, text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        first_line = next(
            (
                line
                for line in lines[:5]
                if not self._extract_email(line)
                and not self._extract_phone_number(line)
                and not self._normalize_section_heading(line)
            ),
            "",
        )
        if first_line and self._looks_like_name(first_line):
            return first_line

        doc = self.nlp("\n".join(lines[:8]))
        for ent in getattr(doc, "ents", []):
            if ent.label_ == "PERSON" and self._looks_like_name(ent.text):
                return ent.text.strip()
        return ""

    def _extract_email(self, text: str) -> str:
        match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
        return match.group(0) if match else ""

    def _extract_phone_number(self, text: str) -> str:
        match = re.search(
            r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?){2,4}\d{3,4}",
            text,
        )
        return match.group(0).strip() if match else ""

    def _extract_skills(self, text: str, sections: dict[str, str]) -> list[str]:
        # Prefer explicit 'Skills' section if present
        skills_section = sections.get("skills")
        if skills_section:
            # split on commas or newlines
            parts = [
                self._normalize_skill(p)
                for p in re.split(r",|\n|\||;", skills_section)
                if p.strip()
            ]
            return self._dedupe([part for part in parts if part])[:24]

        discovered = []
        lowered_text = text.lower()
        for skill in sorted(self.skill_keywords, key=len, reverse=True):
            pattern = rf"(?<![A-Za-z0-9+#]){re.escape(skill)}(?![A-Za-z0-9+#])"
            if re.search(pattern, lowered_text):
                discovered.append(self._normalize_skill(skill))

        if discovered:
            return self._dedupe(discovered)[:24]

        # Fallback: use spaCy named entities or token heuristics.
        doc = self.nlp(text)
        skills = []
        for ent in getattr(doc, "ents", []):
            if ent.label_ in {"ORG", "PRODUCT", "GPE"}:
                skills.append(ent.text)
        if not skills:
            for token in doc:
                if token.is_alpha and getattr(token, "pos_", "") in {"NOUN", "PROPN"}:
                    skills.append(token.text)
        return self._dedupe(skills)[:12]

    def _looks_like_name(self, value: str) -> bool:
        words = value.split()
        if not 2 <= len(words) <= 4:
            return False
        if any(char.isdigit() for char in value):
            return False
        if any(symbol in value for symbol in {"@", "|", "/", "\\"}):
            return False
        return all(re.match(r"^[A-Za-z][A-Za-z'.-]*$", word) for word in words)

    def _normalize_skill(self, value: str) -> str:
        cleaned = re.sub(r"\s+", " ", value.strip(" .:-•\t")).strip()
        display_names = {
            "aws": "AWS",
            "css": "CSS",
            "fastapi": "FastAPI",
            "github": "GitHub",
            "html": "HTML",
            "javascript": "JavaScript",
            "machine learning": "Machine Learning",
            "mysql": "MySQL",
            "nlp": "NLP",
            "node.js": "Node.js",
            "postgresql": "PostgreSQL",
            "power bi": "Power BI",
            "pytorch": "PyTorch",
            "python": "Python",
            "react": "React",
            "scikit-learn": "Scikit-learn",
            "sql": "SQL",
            "sqlalchemy": "SQLAlchemy",
            "tensorflow": "TensorFlow",
            "typescript": "TypeScript",
        }
        return display_names.get(cleaned.lower(), cleaned)

    def _dedupe(self, values: list[str]) -> list[str]:
        seen = set()
        unique = []
        for value in values:
            key = value.strip().lower()
            if value and key not in seen:
                seen.add(key)
                unique.append(value.strip())
        return unique
