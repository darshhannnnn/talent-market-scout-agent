"""Canonical skill alias normalization and deterministic keyword fallback."""

from __future__ import annotations

import re

SKILL_ALIASES: dict[str, str] = {
    "python": "Python",
    "py": "Python",
    "python3": "Python",
    "python 3": "Python",
    "sql": "SQL",
    "structured query language": "SQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgres sql": "PostgreSQL",
    "mysql": "MySQL",
    "sqlite": "SQLite",
    "t-sql": "T-SQL",
    "tsql": "T-SQL",
    "pl/sql": "PL/SQL",
    "plsql": "PL/SQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "ms power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "qlik": "Qlik",
    "qlikview": "QlikView",
    "qlik sense": "Qlik Sense",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "ai": "AI",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "r": "R",
    "r programming": "R",
    "sas": "SAS",
    "spss": "SPSS",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "hadoop": "Hadoop",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "databricks": "Databricks",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "git": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "etl": "ETL",
    "elt": "ELT",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "data analytics": "Data Analytics",
    "data analysis": "Data Analysis",
    "analytics": "Analytics",
    "reporting": "Reporting",
    "business analysis": "Business Analysis",
    "data modeling": "Data Modeling",
    "data warehousing": "Data Warehousing",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "react": "React",
    "reactjs": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "scala": "Scala",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "vba": "VBA",
    "alteryx": "Alteryx",
    "jira": "Jira",
}

# Precomputed punctuation-stripped lookup keys for tolerant matching (e.g. "postgres.sql" -> "PostgreSQL").
_COMPACT_ALIASES: dict[str, str] = {
    re.sub(r"[^a-z0-9]+", "", k): v
    for k, v in SKILL_ALIASES.items()
    if re.sub(r"[^a-z0-9]+", "", k) and k not in {"c++", "c#", "r"}
}

KEYWORD_FALLBACK: list[str] = [
    "Python",
    "SQL",
    "PostgreSQL",
    "MySQL",
    "Excel",
    "Power BI",
    "Tableau",
    "Looker",
    "R",
    "SAS",
    "Pandas",
    "NumPy",
    "Scikit-learn",
    "TensorFlow",
    "PyTorch",
    "Machine Learning",
    "Deep Learning",
    "NLP",
    "Generative AI",
    "LLMs",
    "Apache Spark",
    "PySpark",
    "Apache Airflow",
    "dbt",
    "Snowflake",
    "BigQuery",
    "Amazon Redshift",
    "Databricks",
    "AWS",
    "GCP",
    "Azure",
    "Docker",
    "Kubernetes",
    "Git",
    "CI/CD",
    "ETL",
    "Business Intelligence",
    "Statistics",
    "A/B Testing",
    "Data Visualization",
    "Data Modeling",
    "Data Warehousing",
    "Java",
    "C++",
    "C#",
    "JavaScript",
    "TypeScript",
    "Go",
    "Rust",
    "React",
    "Node.js",
    "FastAPI",
    "Django",
    "Flask",
    "Apache Kafka",
    "MongoDB",
    "VBA",
    "Alteryx",
]

# Aliases safe for deterministic regex matching on raw job text.
_FALLBACK_PATTERNS: list[tuple[re.Pattern[str], str]] = []
for _alias, _canonical in SKILL_ALIASES.items():
    # Skip ambiguous short 1-2 letter tokens except explicit safe ones.
    if len(_alias) <= 2 and _alias not in {"r", "js", "ts", "ml", "dl", "bi", "go", "c#"}:
        continue
    if _alias in {"c++", "c#"}:
        _pat = re.compile(rf"(?<!\w){re.escape(_alias)}(?!\w)", re.IGNORECASE)
    else:
        _pat = re.compile(rf"\b{re.escape(_alias)}\b", re.IGNORECASE)
    _FALLBACK_PATTERNS.append((_pat, _canonical))


def normalize_skill(text: str) -> str:
    """Normalize a skill string to its canonical name (case-insensitive, punctuation-tolerant)."""
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return ""

    lower = raw.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]

    trimmed = re.sub(r"^[\s.,;:/\-()\[\]]+|[\s.,;:/\-()\[\]]+$", "", lower)
    if trimmed in SKILL_ALIASES:
        return SKILL_ALIASES[trimmed]

    spaced = re.sub(r"[._/\-]+", " ", trimmed)
    spaced = re.sub(r"\s+", " ", spaced).strip()
    if spaced in SKILL_ALIASES:
        return SKILL_ALIASES[spaced]

    compact = re.sub(r"[^a-z0-9]+", "", trimmed)
    if compact in _COMPACT_ALIASES:
        return _COMPACT_ALIASES[compact]

    cleaned = re.sub(r"^[\s.,;:\-]+|[\s.,;:\-]+$", "", raw)
    # Collapse case differences on unknown multi-word/lowercase skills (e.g. "data analytics" -> "Data Analytics").
    if cleaned.islower():
        return cleaned.title()
    return cleaned


def extract_skills_keywords(title: str | None, description: str | None) -> set[str]:
    """Deterministically extract canonical skills from posting title and description."""
    combined = f"{title or ''}\n{description or ''}"
    found: set[str] = set()
    for pattern, canonical in _FALLBACK_PATTERNS:
        if pattern.search(combined):
            found.add(canonical)
    return found
