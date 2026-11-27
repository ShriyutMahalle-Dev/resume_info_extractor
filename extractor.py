from io import BytesIO
from pathlib import Path
import re

from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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
                pages = []
                for page in reader.pages:
                    page_text = page.extract_text() or ""
                    if not page_text.strip():
                        try:
                            page_text = page.extract_text(extraction_mode="layout") or ""
                        except TypeError:
                            page_text = ""
                    pages.append(page_text)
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
        "html", "html5", "css", "css3", "bootstrap", "tailwind",
        "react", "angular", "vue", "node.js", "express", "flask", "django", "fastapi",
        "sql", "mysql", "postgresql", "sqlite", "mongodb", "mean", "mern",
        "git", "github", "linux", "docker", "aws", "rest api",
        "data structures", "dsa", "algorithms", "oop", "machine learning"
    ]

    EDUCATION_KEYWORDS = [
        "b.tech", "b.e.", "bca", "mca", "m.tech", "b.sc", "m.sc",
        "diploma", "12th", "hsc", "10th", "ssc",
        "bachelor", "master", "degree", "university", "college", "institute"
    ]

    PASSIVE_PHRASES = [
        "learnt", "learned", "learning", "familiar with", "basic knowledge",
        "basics of", "currently in my first year", "studying", "beginner",
        "exposed to", "undergoing training", "trying to learn",
        "working in the direction", "free time"
    ]

    ACTION_VERBS = [
        "built", "developed", "engineered", "created", "designed",
        "implemented", "deployed", "automated", "optimized", "integrated",
        "architected", "shipped", "solved", "reduced", "improved"
    ]

    def __init__(self, raw_text: str, skills: list[str] | None = None):
        self.raw_text = raw_text or ""
        base_skills = skills if skills is not None else self.DEFAULT_SKILLS
        self.skills = [s.strip().lower() for s in base_skills if s and s.strip()]
        self.lower_text = self.raw_text.lower()
        self.sections = self._split_sections()

    @staticmethod
    def _term_pattern(term: str) -> re.Pattern:
        escaped = re.escape(term.strip().lower())
        prefix = r"(?<![a-z0-9+.#])" if escaped[0].isalnum() else r"(?<!\w)"
        suffix = r"(?![a-z0-9+.#])" if escaped[-1].isalnum() else r"(?!\w)"
        return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)

    def _contains_term(self, term: str, target_lower: str | None = None) -> bool:
        if not term.strip():
            return False
        haystack = self.lower_text if target_lower is None else target_lower
        return bool(self._term_pattern(term).search(haystack))

    def _split_sections(self) -> dict[str, str]:
        sections = {"projects": "", "skills": "", "education": "", "other": ""}
        current = "other"

        for line in self.raw_text.splitlines():
            cleaned = line.strip()
            if not cleaned:
                continue
            low = cleaned.lower()

            if re.match(r"^(projects?|personal projects?|academic projects?)\b", low):
                current = "projects"
                continue
            if re.match(r"^(skills?|technical skills?|tech stack|technologies)\b", low):
                current = "skills"
                continue
            if re.match(r"^(education|academic|qualifications)\b", low):
                current = "education"
                continue

            sections[current] += "\n" + cleaned

        return sections

    def extract_name(self) -> str:
        disallowed_words = {
            "year", "first", "first-year", "second-year", "third-year", "fourth-year",
            "engineering", "engineer", "student", "resume", "cv", "b.tech", "b.e.",
            "computer", "science", "summary", "objective", "skills", "projects",
            "contact", "information", "details", "profile", "about", "education",
            "experience", "maharashtra", "pune", "nagpur", "india", "languages",
            "developer", "undergraduate", "university", "college", "institute",
            "academy", "school", "international", "state", "board",
            "higher", "secondary", "class", "xii", "xi", "x", "hsc", "ssc",
            "completed", "present", "billing", "inventory", "retail", "system",
            "assistant", "distraction-free", "study", "focus", "information",
            "extractor", "screening", "ats", "score", "match", "role", "target"
        }

        lines = self.raw_text.splitlines()[:35]
        best_candidate = None
        best_score = -999

        for idx, raw_line in enumerate(lines):
            cleaned = re.sub(r"\s+", " ", raw_line).strip(" |•·-,")
            if not cleaned or len(cleaned) < 3 or len(cleaned) > 55:
                continue

            low = cleaned.lower()

            # Skip emails, links, phones, or lines with punctuation typical of titles/bullets/dates
            if any(ch in cleaned for ch in "@:/\\|()[]{}—–•·"):
                continue
            if re.search(r"\d", cleaned):
                continue
            if "http" in low or "www." in low or "github.com" in low or "linkedin.com" in low:
                continue

            tokens = cleaned.split()
            if not (2 <= len(tokens) <= 4):
                continue

            normalized_tokens = [re.sub(r"^[.'-]+|[.'-]+$", "", t).lower() for t in tokens]
            if any(not nt or nt in disallowed_words for nt in normalized_tokens):
                continue

            # Every token must look like a name word or initial (e.g., "Shriyut", "R.", "Rajendra")
            if not all(re.fullmatch(r"[A-Za-z]+(?:\.[A-Za-z]+)*\.?", t) for t in tokens):
                continue

            score = 0
            # Earlier lines in the extracted text are much more likely to be the candidate's name
            score += max(0, 25 - idx)
            # Title Case or ALL CAPS is standard for resume names
            if cleaned.istitle() or cleaned.isupper():
                score += 10
            # Typical 3-word Indian full name bonus
            if len(tokens) == 3:
                score += 4

            if score > best_score:
                best_score = score
                best_candidate = cleaned.title() if cleaned.isupper() else cleaned

        return best_candidate or "Not found"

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
        pattern = (
            r"https?://[^\s,;)<>]+|"
            r"www\.[^\s,;)<>]+|"
            r"(?:github\.com|linkedin\.com|leetcode\.com|codechef\.com|hackerrank\.com)/[^\s,;)<>]+"
        )
        urls = re.findall(pattern, self.raw_text, flags=re.IGNORECASE)
        cleaned_links: list[str] = []
        seen: set[str] = set()
        for url in urls:
            normalized = url.rstrip(".,)]")
            if not normalized.lower().startswith(("http://", "https://")):
                normalized = f"https://{normalized.lstrip('/')}"
            key = normalized.lower()
            if key not in seen:
                seen.add(key)
                cleaned_links.append(normalized)
        return cleaned_links

    def extract_skills(self) -> list[str]:
        found: list[str] = []
        uppercase_terms = {"c", "c++", "sql", "html", "html5", "css", "css3", "aws", "oop", "dsa", "mean", "mern"}
        for skill in self.skills:
            if self._contains_term(skill):
                if skill in uppercase_terms:
                    found.append(skill.upper())
                elif skill.islower() and len(skill) > 3:
                    found.append(skill.title())
                else:
                    found.append(skill)
        return found

    def extract_education(self) -> list[str]:
        edu_lines: list[str] = []
        seen: set[str] = set()
        source = self.sections["education"] or self.raw_text
        for line in source.splitlines():
            cleaned = re.sub(r"\s+", " ", line).strip()
            if not cleaned:
                continue
            low = cleaned.lower()
            if any(kw in low for kw in self.EDUCATION_KEYWORDS):
                if low not in seen:
                    seen.add(low)
                    edu_lines.append(cleaned)
        return edu_lines

    def _compute_tfidf_similarity(self, query_text: str) -> float:
        if not self.raw_text.strip() or not query_text.strip():
            return 0.0
        try:
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = vectorizer.fit_transform([self.raw_text, query_text])
            sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
            return round(max(0.0, min(sim, 1.0)) * 100.0, 1)
        except ValueError:
            return 0.0

    def score_against_role(self, required_skills_input: str, role_title: str = "") -> dict:
        """
        Mid-level ATS evaluation combining:
        1. Section-weighted keyword match (Projects > Skills/Resume)
        2. TF-IDF + Cosine Similarity against role + required skills
        3. Builder vs. Passive phrase penalty (flags 'learnt', 'basics of', missing metrics/links)
        """
        raw_items = re.split(r"[,\n;]+", required_skills_input or "")
        required: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            token = item.strip()
            if token and token.lower() not in seen:
                seen.add(token.lower())
                required.append(token)

        clean_role = role_title.strip() or "Target Role"
        if not required:
            return {
                "enabled": False,
                "role_title": clean_role,
                "score": None,
                "matched_count": 0,
                "total_count": 0,
                "matched": [],
                "missing": [],
                "verdict": "No role criteria specified",
                "shortlisted": False,
                "tfidf_similarity": 0.0,
                "passive_phrases": [],
                "action_verbs_found": [],
                "rejection_reasons": [],
                "breakdown": {
                    "weighted_skills": 0.0,
                    "tfidf_match": 0.0,
                    "builder_signal": 0.0,
                },
            }

        projects_low = self.sections["projects"].lower()
        skills_low = self.sections["skills"].lower()

        matched: list[str] = []
        missing: list[str] = []
        weighted_points = 0.0
        max_points = len(required) * 3.0

        for req in required:
            if self._contains_term(req, projects_low):
                matched.append(req)
                weighted_points += 3.0
            elif self._contains_term(req, skills_low) or self._contains_term(req, self.lower_text):
                matched.append(req)
                weighted_points += 1.5
            else:
                missing.append(req)

        # Component 1: Weighted Skills Score (up to 60 pts)
        weighted_skill_score = (weighted_points / max_points) * 60.0

        # Component 2: TF-IDF Contextual Match (up to 25 pts)
        jd_query = f"{clean_role} {' '.join(required)}".strip()
        tfidf_pct = self._compute_tfidf_similarity(jd_query)
        tfidf_score = (tfidf_pct / 100.0) * 25.0

        # Component 3: Builder vs. Passive Signal (up to 15 pts)
        builder_score = 15.0
        rejection_reasons: list[str] = []

        passive_found = [p for p in self.PASSIVE_PHRASES if p in self.lower_text]
        action_haystack = projects_low if projects_low.strip() else self.lower_text
        actions_found = [
            v for v in self.ACTION_VERBS if re.search(rf"\b{re.escape(v)}\b", action_haystack)
        ]
        has_metrics = bool(
            re.search(
                r"\b\d+%|\b\d+x|\b\d+\s*(?:users|clients|records|rows|files|ms|sec|seconds|projects)",
                action_haystack,
            )
        )
        links_found = self.extract_links()

        if passive_found:
            builder_score -= min(len(passive_found) * 4.5, 9.0)
            rejection_reasons.append(
                f"Passive/tutorial phrasing detected ({', '.join(passive_found)}). Prefer action-led project statements."
            )

        if missing:
            rejection_reasons.append(f"Missing required skills: {', '.join(missing)}.")

        if len(actions_found) < 2:
            builder_score -= 3.0
            rejection_reasons.append(
                "Few strong builder verbs in projects (e.g., Built, Engineered, Deployed, Automated)."
            )

        if not has_metrics:
            builder_score -= 2.0
            rejection_reasons.append("No measurable outcomes or numbers found in project descriptions.")

        if not links_found:
            builder_score -= 1.5
            rejection_reasons.append("No GitHub, LinkedIn, or live project links detected.")

        if tfidf_pct < 15.0:
            rejection_reasons.append(
                f"Low TF-IDF contextual similarity ({tfidf_pct}%) with '{clean_role}'."
            )

        builder_score = max(0.0, builder_score)
        final_score = round(min(weighted_skill_score + tfidf_score + builder_score, 100.0))

        # Reject if score is below 65 or if multiple passive phrases are present
        if final_score >= 65 and len(passive_found) < 2:
            verdict = "Strong Match (Shortlist)"
            shortlisted = True
        elif final_score >= 45 and len(passive_found) < 2:
            verdict = "Moderate Match (Review)"
            shortlisted = False
        else:
            verdict = "Rejected (ATS Filter)"
            shortlisted = False

        return {
            "enabled": True,
            "role_title": clean_role,
            "score": final_score,
            "matched_count": len(matched),
            "total_count": len(required),
            "matched": matched,
            "missing": missing,
            "verdict": verdict,
            "shortlisted": shortlisted,
            "tfidf_similarity": tfidf_pct,
            "passive_phrases": passive_found,
            "action_verbs_found": actions_found,
            "rejection_reasons": rejection_reasons,
            "breakdown": {
                "weighted_skills": round(weighted_skill_score, 1),
                "tfidf_match": round(tfidf_score, 1),
                "builder_signal": round(builder_score, 1),
            },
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