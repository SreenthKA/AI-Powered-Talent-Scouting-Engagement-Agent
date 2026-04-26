from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

# Skill vocabulary — matched case-insensitively. Kept in one place so the same
# dictionary is used for JD parsing AND candidate skill matching.
SKILL_VOCAB = [
    # Languages
    "Python", "JavaScript", "TypeScript", "Go", "Java", "Kotlin", "Swift",
    "Objective-C", "Scala", "Rust", "C++", "C#", "Ruby", "PHP", "R", "Bash",
    # Frontend
    "React", "Next.js", "Vue.js", "Angular", "Redux", "HTML", "CSS",
    "TailwindCSS", "Webpack", "Jest", "Storybook", "SwiftUI",
    # Backend
    "Node.js", "Express", "Django", "FastAPI", "Flask", "Spring Boot",
    "GraphQL", "REST APIs", "gRPC", "Microservices", "Prisma",
    # Data / ML
    "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow",
    "Scikit-learn", "XGBoost", "Hugging Face", "LLMs", "RAG", "LangChain",
    "Vector Databases", "MLOps", "Kubeflow", "AWS SageMaker",
    "Pandas", "NumPy", "Statistics", "A/B Testing", "Causal Inference",
    "Tableau", "PowerBI", "Jupyter",
    # Data Eng
    "Apache Spark", "Airflow", "Snowflake", "dbt", "Kafka", "Databricks",
    "Redshift", "BigQuery", "Hadoop", "Kinesis", "Data Modeling",
    # DB
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "SQL", "DynamoDB",
    # Infra
    "AWS", "GCP", "Azure", "Docker", "Kubernetes", "Terraform", "Ansible",
    "Jenkins", "GitLab CI", "CI/CD", "Prometheus", "Grafana", "ELK", "Helm",
    "Linux",
    # Security
    "Application Security", "Penetration Testing", "OWASP", "Cryptography",
    "Threat Modeling", "SOC2", "IAM",
    # Mobile
    "iOS", "Android", "React Native", "Flutter", "Jetpack Compose", "Firebase",
    "Mobile Development",
    # PM / Design
    "Product Strategy", "Roadmapping", "User Research", "Agile",
    "Stakeholder Management", "Jira", "Figma", "OKRs", "Growth",
    # Misc
    "Git", "RabbitMQ",
]

# Role family keywords
ROLE_KEYWORDS = {
    "Backend Engineer": ["backend", "back-end", "server-side", "api engineer"],
    "Frontend Engineer": ["frontend", "front-end", "ui engineer", "web developer"],
    "Full Stack Engineer": ["full stack", "full-stack", "fullstack"],
    "ML Engineer": ["ml engineer", "machine learning engineer", "ai engineer",
                    "applied scientist"],
    "Data Scientist": ["data scientist", "research scientist",
                       "analytics scientist"],
    "DevOps Engineer": ["devops", "sre", "site reliability",
                        "platform engineer", "cloud engineer",
                        "infrastructure engineer"],
    "Data Engineer": ["data engineer", "analytics engineer"],
    "Product Manager": ["product manager", "product owner", " pm ", "group pm"],
    "Mobile Engineer": ["ios engineer", "android engineer", "mobile engineer",
                        "mobile developer"],
    "Security Engineer": ["security engineer", "appsec", "security analyst"],
}

SENIORITY_KEYWORDS = {
    "Junior": ["junior", "entry level", "entry-level", "graduate", "associate"],
    "Mid": ["mid-level", "mid level"],
    "Senior": ["senior", "sr."],
    "Staff": ["staff", "lead engineer"],
    "Principal": ["principal", "distinguished"],
}

WORK_MODES = {
    "remote": ["remote", "work from home", "wfh", "distributed"],
    "hybrid": ["hybrid"],
    "onsite": ["onsite", "on-site", "in office", "in-office"],
}


@dataclass
class ParsedJD:
    title: str
    role_family: Optional[str]
    seniority: Optional[str]
    min_years: Optional[int]
    max_years: Optional[int]
    required_skills: List[str]
    nice_to_have_skills: List[str]
    location: Optional[str]
    work_mode: Optional[str]
    salary_min_usd: Optional[int]
    salary_max_usd: Optional[int]
    raw_text: str = field(repr=False)

    def to_dict(self) -> Dict:
        return asdict(self)


def _find_skills(text: str) -> List[str]:
    """Return skills from vocab present in text (case-insensitive, word-bounded)."""
    found = []
    lower = text.lower()
    for skill in SKILL_VOCAB:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill.lower()) + r"(?![A-Za-z0-9])"
        if re.search(pattern, lower):
            found.append(skill)
    # Preserve order of first occurrence, dedupe
    seen = set()
    out = []
    for s in found:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


def _extract_required_vs_nice(text: str) -> tuple[List[str], List[str]]:
    """
    Split detected skills into required vs nice-to-have based on section
    headings. If no sections are detected, all skills are considered required.
    """
    text_l = text.lower()
    # Find "nice to have" / "preferred" / "bonus" section start
    nice_markers = [
        "nice to have", "nice-to-have", "preferred qualifications",
        "bonus points", "preferred", "good to have",
    ]
    nice_idx = -1
    for m in nice_markers:
        idx = text_l.find(m)
        if idx >= 0 and (nice_idx == -1 or idx < nice_idx):
            nice_idx = idx

    if nice_idx < 0:
        return _find_skills(text), []

    required_text = text[:nice_idx]
    nice_text = text[nice_idx:]
    req = _find_skills(required_text)
    nice = _find_skills(nice_text)
    # Skills in both lists count as required (stronger signal)
    nice = [s for s in nice if s not in req]
    return req, nice


def _extract_years(text: str) -> tuple[Optional[int], Optional[int]]:
    """Detect experience range like '3-5 years', '5+ years', 'at least 4 years'."""
    text_l = text.lower()
    # Range
    m = re.search(r"(\d+)\s*[-to–]+\s*(\d+)\s*\+?\s*years", text_l)
    if m:
        return int(m.group(1)), int(m.group(2))
    # X+ years
    m = re.search(r"(\d+)\s*\+\s*years", text_l)
    if m:
        return int(m.group(1)), None
    # At least X years
    m = re.search(r"(?:at least|minimum of|min\.?)\s*(\d+)\s*years", text_l)
    if m:
        return int(m.group(1)), None
    # X years
    m = re.search(r"(\d+)\s*years of experience", text_l)
    if m:
        return int(m.group(1)), None
    return None, None


def _extract_seniority(text: str) -> Optional[str]:
    text_l = text.lower()
    for level, kws in SENIORITY_KEYWORDS.items():
        for kw in kws:
            if kw in text_l:
                return level
    return None


def _extract_role_family(text: str) -> Optional[str]:
    text_l = text.lower()
    for role, kws in ROLE_KEYWORDS.items():
        for kw in kws:
            if kw in text_l:
                return role
    return None


def _extract_work_mode(text: str) -> Optional[str]:
    text_l = text.lower()
    for mode, kws in WORK_MODES.items():
        for kw in kws:
            if kw in text_l:
                return mode
    return None


def _extract_location(text: str) -> Optional[str]:
    # Try to match a 'Location:' line, else well-known cities
    m = re.search(r"location\s*[:\-]\s*([A-Za-z ,\(\)/]+)", text, re.IGNORECASE)
    if m:
        loc = m.group(1).strip().split("\n")[0].strip()
        if loc:
            return loc
    cities = [
        "Bangalore", "Bengaluru", "Hyderabad", "Mumbai", "Pune", "Delhi",
        "Chennai", "San Francisco", "New York", "Seattle", "Austin", "London",
        "Berlin", "Singapore", "Toronto", "Dubai", "Amsterdam", "Sydney",
    ]
    for city in cities:
        if re.search(r"\b" + city + r"\b", text, re.IGNORECASE):
            return city
    return None


def _extract_title(text: str) -> str:
    # First non-empty line is usually the title
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return "Untitled Role"


def _extract_salary(text: str) -> tuple[Optional[int], Optional[int]]:
    """Return (min_usd, max_usd). Supports $, USD, INR lakhs."""
    # $120k-$150k or $120,000-$150,000
    m = re.search(r"\$\s*(\d{2,3})[kK]?\s*[-to–]+\s*\$?\s*(\d{2,3})[kK]?",
                  text)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo < 1000:
            lo *= 1000
        if hi < 1000:
            hi *= 1000
        return lo, hi
    # INR lakhs: 25-40 LPA
    m = re.search(r"(\d{1,3})\s*[-to–]+\s*(\d{1,3})\s*(?:lpa|lakhs|l p a)",
                  text, re.IGNORECASE)
    if m:
        lo = int(m.group(1)) * 100000 // 83  # rough INR→USD
        hi = int(m.group(2)) * 100000 // 83
        return lo, hi
    return None, None


def parse_jd(text: str) -> ParsedJD:
    """Parse a JD into a structured ParsedJD object."""
    if not text or not text.strip():
        raise ValueError("Empty JD text")

    title = _extract_title(text)
    role = _extract_role_family(text)
    seniority = _extract_seniority(text)
    min_years, max_years = _extract_years(text)
    required, nice = _extract_required_vs_nice(text)
    location = _extract_location(text)
    work_mode = _extract_work_mode(text)
    salary_min, salary_max = _extract_salary(text)

    return ParsedJD(
        title=title,
        role_family=role,
        seniority=seniority,
        min_years=min_years,
        max_years=max_years,
        required_skills=required,
        nice_to_have_skills=nice,
        location=location,
        work_mode=work_mode,
        salary_min_usd=salary_min,
        salary_max_usd=salary_max,
        raw_text=text,
    )


if __name__ == "__main__":
    sample = """
    Senior Backend Engineer — Payments Platform

    Location: Bangalore (Hybrid)

    We are looking for a Senior Backend Engineer with 5+ years of experience
    to join our payments team.

    Required:
    - Strong Python and FastAPI experience
    - PostgreSQL, Redis, Kafka
    - AWS and Docker
    - REST APIs and Microservices

    Nice to have:
    - Kubernetes, Terraform
    - gRPC, GraphQL

    Compensation: $120k-$160k
    """
    parsed = parse_jd(sample)
    import json
    print(json.dumps(parsed.to_dict(), indent=2, default=str))
