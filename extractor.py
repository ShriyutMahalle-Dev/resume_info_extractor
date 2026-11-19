from io import BytesIO
from pathlib import Path
import re
from docx import Document
from pypdf import PdfReader


def extract_text_from_upload(uploaded_file, pasted_text: str = "") -> tuple[str, str]:
    """
    Extract plain text from an uploaded resume (.txt, .pdf, .docx) or pasted text.
    Returns (text, error_message).
    """
    if uploaded_file and uploaded_file.filename:
        ext = Path(uploaded_file.filename).suffix.lower()
        raw_bytes = uploaded_file.read()

        if not raw_bytes:
            return "", "The uploaded file is empty."

        if ext == ".txt":
            text = raw_bytes.decode("utf-8", errors="ignore").strip()
            if not text:
                return "", "No readable text found in this .txt file."
            return text, ""

        if ext == ".pdf":
            try:
                reader = PdfReader(BytesIO(raw_bytes))
                pages = [page.extract_text() or "" for page in reader.pages]
                text = "\n".join(pages).strip()
                if not text:
                    return "", "Could not extract text from this PDF (it may be scanned or image-based)."
                return text, ""
            except Exception as exc:
                return "", f"Failed to read PDF file: {exc}"

        if ext == ".docx":
            try:
                doc = Document(BytesIO(raw_bytes))
                parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                for table in doc.tables:
                    for row in table.rows:
                        cells = [c.text.strip() for c in row.cells if c.text.strip()]
                        if cells:
                            parts.append(" | ".join(cells))
                text = "\n".join(parts).strip()
                if not text:
                    return "", "No readable text found in this .docx file."
                return text, ""
            except Exception as exc:
                return "", f"Failed to read DOCX file: {exc}"

        return "", "Unsupported file format. Please upload a .txt, .pdf, or .docx file."

    if pasted_text and pasted_text.strip():
        return pasted_text.strip(), ""

    return "", "Please upload a resume (.txt, .pdf, .docx) or paste resume text."


class ResumeExtractor:
    DEFAULT_SKILLS = [
        "python", "c", "c++", "java", "javascript", "typescript",
        "html", "css", "bootstrap", "react", "node.js", "flask", "django",
        "sql", "mysql", "postgresql", "sqlite", "mongodb",
        "git", "github", "linux", "docker", "aws", "rest api",
        "data structures", "algorithms", "oop", "machine learning"
    ]

    EDUCATION_KEYWORDS = [
        "b.tech", "b.e.", "bca", "mca", "m.tech", "b.sc", "m.sc",
        "diploma", "12th", "hsc", "10th", "ssc",
        "bachelor", "master", "degree", "university", "college", "institute"
    ]

    def __init__(self, raw_text: str, skills: list[str] | None = None):
        self.raw_text = raw_text or ""
        base_skills = skills if skills is not None else self.DEFAULT_SKILLS
        self.skills = [s.strip().lower() for s in base_skills if s and s.strip()]
        self.lower_text = self.raw_text.lower()

    @staticmethod
    def _term_pattern(term: str) -> re.Pattern:
        escaped = re.escape(term.strip().lower())
        prefix = r"(?<![a-z0-9+.#])" if escaped[0].isalnum() else r"(?<!\w)"
        suffix = r"(?![a-z0-9+.#])" if escaped[-1].isalnum() else r"(?!\w)"
        return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)

    def _contains_term(self, term: str) -> bool:
        if not term.strip():
            return False
        return bool(self._term_pattern(term).search(self.lower_text))

    def extract_name(self) -> str:
        for line in self.raw_text.splitlines():
            cleaned = line.strip()
            if not cleaned:
                continue
            if "@" in cleaned or "http" in cleaned.lower() or "www." in cleaned.lower():
                continue
            if re.fullmatch(r"[+\d\s().-]{7,}", cleaned):
                continue
            if len(cleaned) <= 70:
                return cleaned
        return "Not found"

    def extract_email(self) -> str:
        match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", self.raw_text)
        return match.group(0) if match else "Not found"

    def extract_phone(self) -> str:
        matches = re.findall(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4}", self.raw_text)
        for candidate in matches:
            digits = re.sub(r"\D", "", candidate)
            if 10 <= len(digits) <= 13:
                return candidate.strip()
        return "Not found"

    def extract_links(self) -> list[str]:
        urls = re.findall(r"https?://[^\s,;)<>]+|www\.[^\s,;)<>]+", self.raw_text, flags=re.IGNORECASE)
        cleaned_links: list[str] = []
        seen: set[str] = set()
        for url in urls:
            normalized = url.rstrip(".,)]")
            if normalized.lower().startswith("www."):
                normalized = f"https://{normalized}"
            key = normalized.lower()
            if key not in seen:
                seen.add(key)
                cleaned_links.append(normalized)
        return cleaned_links

    def extract_skills(self) -> list[str]:
        found: list[str] = []
        for skill in self.skills:
            if self._contains_term(skill):
                found.append(skill.title() if skill.islower() and len(skill) > 3 else skill.upper() if skill in {"c", "c++", "sql", "html", "css", "aws", "oop"} else skill)
        return found

    def extract_education(self) -> list[str]:
        edu_lines: list[str] = []
        seen: set[str] = set()
        for line in self.raw_text.splitlines():
            cleaned = re.sub(r"\s+", " ", line).strip()
            if not cleaned:
                continue
            low = cleaned.lower()
            if any(kw in low for kw in self.EDUCATION_KEYWORDS):
                if low not in seen:
                    seen.add(low)
                    edu_lines.append(cleaned)
        return edu_lines

    def score_against_role(self, required_skills_input: str, role_title: str = "") -> dict:
        """
        Compare resume against comma/newline-separated required skills or keywords.
        Returns match score, matched skills, missing skills, and HR screening verdict.
        """
        raw_items = re.split(r"[,\n;]+", required_skills_input or "")
        required: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            token = item.strip()
            if token and token.lower() not in seen:
                seen.add(token.lower())
                required.append(token)

        if not required:
            return {
                "enabled": False,
                "role_title": role_title.strip(),
                "score": None,
                "matched": [],
                "missing": [],
                "verdict": "No role criteria specified",
            }

        matched = [req for req in required if self._contains_term(req)]
        missing = [req for req in required if not self._contains_term(req)]
        score = round((len(matched) / len(required)) * 100)

        if score >= 75:
            verdict = "Strong Match (Shortlist)"
        elif score >= 45:
            verdict = "Moderate Match (Review)"
        else:
            verdict = "Low Match (Skill Gaps)"

        return {
            "enabled": True,
            "role_title": role_title.strip() or "Target Role",
            "score": score,
            "matched_count": len(matched),
            "total_count": len(required),
            "matched": matched,
            "missing": missing,
            "verdict": verdict,
        }

    def extract_all(self) -> dict:
        return {
            "name": self.extract_name(),
            "email": self.extract_email(),
            "phone": self.extract_phone(),
            "links": self.extract_links(),
            "skills": self.extract_skills(),
            "education": self.extract_education(),
        }