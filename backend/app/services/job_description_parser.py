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


class JobDescriptionParser:
    """Parse extracted job description text into structured JSON."""

    def __init__(self) -> None:
        self.nlp = self._load_spacy_model()
        self.section_aliases = {
            "required_skills": {
                "required skills",
                "must have skills",
                "must-have skills",
                "technical requirements",
                "requirements",
                "required qualifications",
                "minimum qualifications",
            },
            "preferred_skills": {
                "preferred skills",
                "nice to have",
                "nice-to-have",
                "good to have",
                "preferred qualifications",
                "bonus skills",
            },
            "experience": {
                "experience",
                "experience required",
                "required experience",
                "minimum experience",
            },
            "education": {
                "education",
                "education requirements",
                "educational requirements",
                "qualification",
                "qualifications",
            },
            "responsibilities": {
                "responsibilities",
                "roles and responsibilities",
                "duties",
                "what you will do",
                "key responsibilities",
            },
            "skills": {
                "skills",
                "technical skills",
                "technology stack",
                "tech stack",
            },
        }
        self.skill_keywords = {
            "aws",
            "azure",
            "css",
            "docker",
            "excel",
            "fastapi",
            "flask",
            "git",
            "html",
            "java",
            "javascript",
            "kubernetes",
            "langchain",
            "machine learning",
            "mongodb",
            "mysql",
            "nlp",
            "node.js",
            "pandas",
            "postgresql",
            "python",
            "pytorch",
            "react",
            "scikit-learn",
            "sql",
            "sqlalchemy",
            "tensorflow",
            "typescript",
        }
        self.stop_keywords = {
            "and",
            "are",
            "candidate",
            "company",
            "experience",
            "including",
            "job",
            "knowledge",
            "looking",
            "preferred",
            "required",
            "requirements",
            "responsibilities",
            "role",
            "skills",
            "team",
            "the",
            "with",
            "work",
            "years",
        }

    def parse(self, text: str) -> dict[str, Any]:
        cleaned = self._clean_text(text)
        sections = self._detect_sections(cleaned)
        logger.info(
            "Parsed job description into %d detected sections: %s",
            len(sections),
            sorted(sections),
        )

        return {
            "job_title": self._extract_title(cleaned, sections),
            "company_name": self._extract_company(cleaned, sections),
            "required_skills": self._extract_skills(sections, required=True),
            "preferred_skills": self._extract_skills(sections, required=False),
            "required_experience": self._extract_section(sections, ["experience"]),
            "education_requirements": self._extract_section(sections, ["education"]),
            "responsibilities": self._extract_section(sections, ["responsibilities"]),
            "keywords": self._extract_keywords(cleaned),
        }

    def _load_spacy_model(self) -> Any:
        if spacy is None:
            logger.warning("spaCy unavailable; using lightweight blank NLP fallback")
            return BlankNlp()
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            logger.warning(
                "spaCy model 'en_core_web_sm' not available; using blank model"
            )
            return spacy.blank("en")

    def _clean_text(self, text: str) -> str:
        lines = [line.strip() for line in text.replace("\r", "").splitlines()]
        return "\n".join(line for line in lines if line)

    def _detect_sections(self, text: str) -> dict[str, str]:
        sections: dict[str, list[str]] = {}
        current: str | None = None

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            heading, inline_value = self._split_inline_section(stripped)
            if heading:
                current = heading
                sections[current] = []
                if inline_value:
                    sections[current].append(inline_value)
                continue

            if current:
                sections[current].append(stripped)

        return {key: "\n".join(lines).strip() for key, lines in sections.items()}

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

    def _extract_title(self, text: str, sections: dict[str, str]) -> str:
        title_match = re.search(
            r"^(?:job\s+title|title|position|role)\s*[:\-]\s*(.+)$",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if title_match:
            return title_match.group(1).strip()

        for line in text.splitlines()[:6]:
            stripped = line.strip()
            if not stripped or self._normalize_section_heading(stripped):
                continue
            if re.match(
                r"^(company|about|location)\s*[:\-]",
                stripped,
                flags=re.IGNORECASE,
            ):
                continue
            if len(stripped.split()) <= 8:
                return re.sub(
                    r"\s+at\s+.+$", "", stripped, flags=re.IGNORECASE
                ).strip()
        return ""

    def _extract_company(self, text: str, sections: dict[str, str]) -> str:
        company_match = re.search(
            r"^(?:company|organization|employer)\s*[:\-]\s*(.+)$",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if company_match:
            return company_match.group(1).strip()

        for line in text.splitlines()[:6]:
            at_match = re.search(r"\bat\s+([A-Z][A-Za-z0-9&.,' -]{2,})", line)
            if at_match:
                return at_match.group(1).strip(" .,-")

        title = self._extract_title(text, sections)
        at_match = re.search(r"\bat\s+([A-Z][A-Za-z0-9&.,' -]{2,})", title)
        if at_match:
            return at_match.group(1).strip(" .,-")

        lines = [line for line in text.splitlines() if line.strip()]
        for line in lines[1:4]:
            if self._normalize_section_heading(line):
                continue
            if re.match(
                r"^(location|job\s+title|title|role)\s*[:\-]",
                line,
                flags=re.IGNORECASE,
            ):
                continue
            if len(line.split()) <= 6:
                return line.strip()
        return ""

    def _extract_skills(self, sections: dict[str, str], required: bool) -> list[str]:
        if required:
            candidate = sections.get("required_skills") or sections.get("skills")
        else:
            candidate = sections.get("preferred_skills")

        if not candidate:
            return []
        return self._extract_skill_terms(candidate)[:50]

    def _extract_section(self, sections: dict[str, str], keys: list[str]) -> str:
        for key in keys:
            if key in sections:
                return sections[key]
        return ""

    def _extract_keywords(self, text: str) -> list[str]:
        known_skills = self._extract_skill_terms(text)
        doc = self.nlp(text)
        frequency: dict[str, int] = {}

        for token in doc:
            if token.is_alpha and token.pos_ in {"NOUN", "PROPN"} and len(token.text) > 2:
                key = (token.lemma_ or token.text).lower()
                if key not in self.stop_keywords:
                    frequency[key] = frequency.get(key, 0) + 1

        if not frequency:
            words = re.findall(r"\b[A-Za-z][A-Za-z+#.-]{2,}\b", text)
            for word in words:
                key = word.lower().strip(".-")
                if key not in self.stop_keywords:
                    frequency[key] = frequency.get(key, 0) + 1

        sorted_keywords = [
            key
            for key, _ in sorted(
                frequency.items(), key=lambda item: item[1], reverse=True
            )
        ]
        keywords = known_skills + [
            self._title_case_keyword(keyword) for keyword in sorted_keywords
        ]
        return self._dedupe(keywords)[:30]

    def _normalize_section_heading(self, line: str) -> str | None:
        normalized = re.sub(r"[:\-]+$", "", line.strip().lower())
        normalized = re.sub(r"\s+", " ", normalized)
        if len(normalized.split()) > 5:
            return None

        for canonical, aliases in self.section_aliases.items():
            if normalized in aliases:
                return canonical
        return None

    def _extract_skill_terms(self, text: str) -> list[str]:
        discovered = []
        cleaned_lines = [
            re.sub(r"^[\-*\d.)\s]+", "", line).strip()
            for line in text.splitlines()
            if line.strip()
        ]

        split_parts = []
        for line in cleaned_lines:
            split_parts.extend(re.split(r",|;|\||/", line))

        for part in split_parts:
            candidate = re.sub(
                r"^(?:experience\s+with|knowledge\s+of|proficiency\s+in|strong\s+)?",
                "",
                part.strip(),
                flags=re.IGNORECASE,
            ).strip(" .:-")
            if self._looks_like_skill(candidate):
                discovered.append(self._normalize_skill(candidate))

        lowered = text.lower()
        for skill in sorted(self.skill_keywords, key=len, reverse=True):
            pattern = rf"(?<![A-Za-z0-9+#]){re.escape(skill)}(?![A-Za-z0-9+#])"
            if re.search(pattern, lowered):
                discovered.append(self._normalize_skill(skill))

        return self._dedupe(discovered)

    def _looks_like_skill(self, value: str) -> bool:
        if not value or len(value) > 40:
            return False
        if any(char.isdigit() for char in value):
            return False
        if value.lower() in self.stop_keywords:
            return False
        if len(value.split()) > 4:
            return False
        return bool(re.search(r"[A-Za-z+#.]", value))

    def _normalize_skill(self, value: str) -> str:
        cleaned = re.sub(r"\s+", " ", value.strip(" .:-\t")).strip()
        display_names = {
            "aws": "AWS",
            "css": "CSS",
            "fastapi": "FastAPI",
            "html": "HTML",
            "javascript": "JavaScript",
            "langchain": "LangChain",
            "machine learning": "Machine Learning",
            "mongodb": "MongoDB",
            "mysql": "MySQL",
            "nlp": "NLP",
            "node.js": "Node.js",
            "postgresql": "PostgreSQL",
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

    def _title_case_keyword(self, value: str) -> str:
        if value in {"api", "apis", "css", "html", "nlp", "sql"}:
            return value.upper()
        return self._normalize_skill(value)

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
