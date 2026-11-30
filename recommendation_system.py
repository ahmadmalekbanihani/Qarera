"""Recommendations based on the supplied Qareera approved-certifications workbook."""
import os
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(os.getenv("COURSES_CSV_PATH", Path(__file__).with_name("courses.csv")))

REQUIRED_COLUMNS = [
    "Certification Name",
    "Issuing Organization",
    "Exam Code",
    "Required Proctored Exam?",
    "Official Cert Link",
    "معتمد/غير معتمد",
]

def load_courses() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Course dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig").fillna("")
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df

def _text(row) -> str:
    fields = [
        row.get("Certification Name", ""),
        row.get("Issuing Organization", ""),
        row.get("Exam Code", ""),
        row.get("Required Proctored Exam?", ""),
    ]
    return " ".join(str(value) for value in fields if str(value).strip())

def query_database(
    query: str = "",
    organization: str | None = None,
    proctored_exam: str | None = None,
    approved_only: bool = True,
    top_k: int = 6,
) -> list[dict]:
    """Return ranked certification records using only fields present in the workbook.

    proctored_exam may be 'yes', 'no', or None. The workbook contains descriptive
    values as well as plain Yes/No, so matching is based on the stored text.
    """
    df = load_courses()
    if approved_only:
        df = df[df["معتمد/غير معتمد"].astype(str).str.strip() == "معتمد"]

    if organization:
        needle = organization.strip().casefold()
        df = df[df["Issuing Organization"].astype(str).str.casefold().str.contains(needle, na=False)]

    if proctored_exam:
        value = proctored_exam.strip().casefold()
        if value not in {"yes", "no"}:
            raise ValueError("proctored_exam must be 'yes', 'no', or omitted.")
        series = df["Required Proctored Exam?"].astype(str).str.strip().str.casefold()
        if value == "yes":
            df = df[series.str.startswith("yes", na=False)]
        else:
            df = df[series.str.startswith("no", na=False)]

    if df.empty:
        return []

    query = (query or "").strip()
    if query:
        corpus = df.apply(_text, axis=1).tolist()
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words=None)
        matrix = vectorizer.fit_transform(corpus + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        df = df.copy()
        df["_score"] = scores
        df = df.sort_values("_score", ascending=False, kind="stable")
    else:
        df = df.copy()
        df["_score"] = 0.0

    result = df.head(max(1, min(int(top_k), 50))).copy()
    result["_score"] = result["_score"].round(4)
    # Convert pandas/numpy values to plain JSON-compatible Python values.
    return result.drop(columns=["_score"]).assign(
        relevance_score=result["_score"].values
    ).to_dict(orient="records")
