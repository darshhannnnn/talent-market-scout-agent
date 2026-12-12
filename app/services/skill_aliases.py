"""Canonical skill alias normalization, generic-term filtering, and keyword matching."""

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
    "artificial intelligence": "AI",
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
    "oci": "Oracle Cloud Infrastructure (OCI)",
    "oracle cloud": "Oracle Cloud Infrastructure (OCI)",
    "oracle cloud infrastructure": "Oracle Cloud Infrastructure (OCI)",
    "oracle cloud infrastructure (oci)": "Oracle Cloud Infrastructure (OCI)",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "git": "Git",
    "github": "Git",
    "gitlab": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "etl": "ETL",
    "elt": "ELT",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "statistical modeling": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "data analytics": "Analytics",
    "data analysis": "Analytics",
    "analytics": "Analytics",
    "reporting": "Reporting",
    "business analysis": "Business Analysis",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "data warehousing": "Data Warehousing",
    "java": "Java",
    "c": "C",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    ".net": ".NET",
    "net": ".NET",
    "dotnet": ".NET",
    ".net core": ".NET",
    "asp.net": ".NET",
    "aspnet": ".NET",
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
    "ssrs": "SSRS",
    "ssis": "SSIS",
    "google analytics": "Google Analytics",
    "matplotlib": "Matplotlib",
    "seaborn": "Seaborn",
    "scipy": "SciPy",
    "pytest": "pytest",
    "terraform": "Terraform",
    "linux": "Linux",
}

# Generic job functions / broad fields excluded after normalization so concrete tools & methods surface.
GENERIC_TERMS: frozenset[str] = frozenset(
    {
        "ai",
        "artificial intelligence",
        "analytics",
        "data analytics",
        "data analysis",
        "data science",
        "reporting",
        "business intelligence",
        "business analysis",
        "application development",
        "data engineering",
        "data quality",
        "data management",
        "software engineering",
        "project management",
        "product management",
        "data",
        "engineering",
        "analysis",
        "communication",
        "leadership",
        "teamwork",
        "problem solving",
    }
)

# Precomputed punctuation-stripped lookup keys for tolerant matching (e.g. "postgres.sql" -> "PostgreSQL").
_COMPACT_ALIASES: dict[str, str] = {
    re.sub(r"[^a-z0-9]+", "", k): v
    for k, v in SKILL_ALIASES.items()
    if re.sub(r"[^a-z0-9]+", "", k) and k not in {"c", "c++", "c#", "r", "go", "net"}
}

KEYWORD_FALLBACK: list[str] = [
    "Python",
    "SQL",
    "PostgreSQL",
    "MySQL",
    "SQLite",
    "T-SQL",
    "PL/SQL",
    "Excel",
    "Power BI",
    "Tableau",
    "Looker",
    "Qlik",
    "QlikView",
    "Qlik Sense",
    "R",
    "SAS",
    "SPSS",
    "Pandas",
    "NumPy",
    "SciPy",
    "Scikit-learn",
    "Matplotlib",
    "Seaborn",
    "TensorFlow",
    "PyTorch",
    "Machine Learning",
    "Deep Learning",
    "NLP",
    "Generative AI",
    "LLMs",
    "Apache Spark",
    "PySpark",
    "Hadoop",
    "Apache Airflow",
    "dbt",
    "Snowflake",
    "BigQuery",
    "Amazon Redshift",
    "Databricks",
    "AWS",
    "GCP",
    "Azure",
    "Oracle Cloud Infrastructure (OCI)",
    "Docker",
    "Kubernetes",
    "Git",
    "CI/CD",
    "ETL",
    "ELT",
    "Statistics",
    "A/B Testing",
    "Data Visualization",
    "Data Modeling",
    "Data Warehousing",
    "Google Analytics",
    "SSRS",
    "SSIS",
    "Java",
    "C",
    "C++",
    "C#",
    ".NET",
    "JavaScript",
    "TypeScript",
    "Go",
    "Rust",
    "React",
    "Node.js",
    "FastAPI",
    "Django",
    "Flask",
    "Scala",
    "Apache Kafka",
    "MongoDB",
    "VBA",
    "Alteryx",
    "Jira",
    "Terraform",
    "Linux",
]

# Aliases safe for deterministic word-boundary regex matching on raw job text.
_FALLBACK_PATTERNS: list[tuple[re.Pattern[str], str]] = []
for _alias, _canonical in SKILL_ALIASES.items():
    if _canonical.lower() in GENERIC_TERMS:
        continue
    # Skip bare 'c' and bare 'net' here; handled via dedicated strict patterns below.
    if _alias in {"c", "net"}:
        continue
    # Skip ambiguous short 1-2 letter tokens except explicit safe ones.
    if len(_alias) <= 2 and _alias not in {"r", "js", "ts", "ml", "dl", "go", "c#"}:
        continue
    if _alias in {".net", ".net core", "asp.net"}:
        _pat = re.compile(rf"(?:^|(?<!\w)){re.escape(_alias)}(?!\w)", re.IGNORECASE)
    elif _alias in {"c++", "c#"}:
        _pat = re.compile(rf"(?<!\w){re.escape(_alias)}(?!\w)", re.IGNORECASE)
    elif _alias in {"r", "go"}:
        # Match uppercase R / Go only with strict word boundaries so common English words never match.
        _pat = re.compile(rf"\b{re.escape(_alias.upper() if _alias == 'r' else 'Go')}\b")
    else:
        _pat = re.compile(rf"\b{re.escape(_alias)}\b", re.IGNORECASE)
    _FALLBACK_PATTERNS.append((_pat, _canonical))

# Standalone uppercase 'C' only matches in explicit programming-language list or preposition context.
_C_LANG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<![\w-])C\s*[,/]\s*"
        r"(?:C\+\+(?![\w+])|Python\b|Java\b|JavaScript\b|TypeScript\b|Rust\b|Go\b|SQL\b|Ruby\b|Scala\b|Perl\b|Assembly\b)"
    ),
    re.compile(
        r"(?:C\+\+|Python|Java|JavaScript|TypeScript|Rust|Go|SQL|Ruby|Scala|Perl|Assembly)\s*[,/]\s*C(?![\w+#-])"
    ),
    re.compile(
        r"(?i:\b(?:in|using|with))\s+C(?=\s*(?:[,.;:)!?/\]]|$|\s+(?:and|or|to|for|with|on|programming|language|code|development)\b))(?![-\w+#])"
    ),
    re.compile(r"(?<![\w-])C\s+(?:programming|language)\b"),
)


def is_generic_skill(skill_name: str) -> bool:
    """Return True if a normalized skill name is a broad job function or generic field."""
    return skill_name.strip().lower() in GENERIC_TERMS


def normalize_skill(text: str) -> str:
    """Normalize a skill string to its canonical name (case-insensitive, punctuation-tolerant)."""
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return ""

    lower = raw.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]

    # Preserve leading dot (e.g. '.NET', '.NET Core') while trimming wrapping punctuation.
    trimmed = re.sub(r"^[\s,;:/\-()\[\]]+|[\s.,;:/\-()\[\]]+$", "", lower)
    if trimmed in SKILL_ALIASES:
        return SKILL_ALIASES[trimmed]

    spaced = re.sub(r"[._/\-]+", " ", trimmed)
    spaced = re.sub(r"\s+", " ", spaced).strip()
    if spaced in SKILL_ALIASES:
        return SKILL_ALIASES[spaced]

    compact = re.sub(r"[^a-z0-9]+", "", trimmed)
    if compact in _COMPACT_ALIASES:
        return _COMPACT_ALIASES[compact]

    cleaned = re.sub(r"^[\s,;:\-]+|[\s.,;:\-]+$", "", raw)
    if cleaned.islower():
        return cleaned.title()
    return cleaned


def extract_skills_keywords(title: str | None, description: str | None) -> set[str]:
    """Deterministically extract canonical concrete skills from posting title and description."""
    combined = f"{title or ''}\n{description or ''}"
    found: set[str] = set()
    for pattern, canonical in _FALLBACK_PATTERNS:
        if not is_generic_skill(canonical) and pattern.search(combined):
            found.add(canonical)
    if any(pat.search(combined) for pat in _C_LANG_PATTERNS):
        found.add("C")
    return found
