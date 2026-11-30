"""Gemini-powered certification recommendations grounded in Qareera's dataset."""
import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(os.getenv("COURSES_CSV_PATH", str(Path(__file__).with_name("courses.csv"))))
REQUIRED_COLUMNS = [
    "Certification Name", "Issuing Organization", "Exam Code",
    "Required Proctored Exam?", "Official Cert Link", "معتمد/غير معتمد",
]

def load_courses() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Course dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig").fillna("")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df

def _record_text(row: pd.Series) -> str:
    fields = [
        row.get("Certification Name", ""), row.get("Issuing Organization", ""),
        row.get("Exam Code", ""), row.get("Required Proctored Exam?", ""),
    ]
    return " ".join(str(value) for value in fields if str(value).strip())

def _shortlist_candidates(df: pd.DataFrame, query: str, limit: int = 35) -> pd.DataFrame:
    """Shortlist records locally; Gemini performs the final semantic ranking."""
    corpus = df.apply(_record_text, axis=1).tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    candidates = df.copy()
    candidates["_retrieval_score"] = scores
    return candidates.sort_values("_retrieval_score", ascending=False, kind="stable").head(
        min(limit, len(candidates))
    ).copy()

def query_database(
    query: str = "",
    organization: Optional[str] = None,
    proctored_exam: Optional[str] = None,
    approved_only: bool = True,
    top_k: int = 6,
) -> list[dict]:
    """Gemini understands the student's request and ranks real catalogue records."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured on the server.")
    student_query = (query or "").strip()
    if not student_query:
        raise ValueError("Please describe the student's interests, skills, or career goal.")
    try:
        requested_count = max(1, min(int(top_k), 10))
    except (TypeError, ValueError):
        requested_count = 6

    df = load_courses()
    if approved_only:
        df = df[df["معتمد/غير معتمد"].astype(str).str.strip() == "معتمد"]
    if organization:
        needle = organization.strip().casefold()
        df = df[df["Issuing Organization"].astype(str).str.casefold().str.contains(needle, na=False)]
    if proctored_exam:
        choice = proctored_exam.strip().casefold()
        if choice not in {"yes", "no"}:
            raise ValueError("proctored_exam must be 'yes', 'no', or omitted.")
        exam_values = df["Required Proctored Exam?"].astype(str).str.strip().str.casefold()
        df = df[exam_values.str.startswith(choice, na=False)]
    if df.empty:
        return []

    candidates = _shortlist_candidates(df, student_query, limit=35)
    candidate_records = []
    for candidate_id, (_, row) in enumerate(candidates.iterrows(), start=1):
        candidate_records.append({
            "candidate_id": candidate_id,
            "certification_name": str(row.get("Certification Name", "")),
            "issuing_organization": str(row.get("Issuing Organization", "")),
            "exam_code": str(row.get("Exam Code", "")),
            "required_proctored_exam": str(row.get("Required Proctored Exam?", "")),
            "official_cert_link": str(row.get("Official Cert Link", "")),
            "approval_status": str(row.get("معتمد/غير معتمد", "")),
        })

    prompt = f"""
You are Qareera, an AI certification and IT learning guidance assistant.
Rank the most relevant certifications for the student's goals using only the catalogue.

Strict rules:
- Select only candidate_id values in the catalogue.
- Never invent names, organizations, exam codes, links, or approval status.
- Do not assume price, difficulty, duration, or delivery format; these aren't in the data.
- Explain relevance in clear student-friendly language.
- If there is no suitable match, return an empty recommendations list.
- Return valid JSON only in this structure:
{{"recommendations":[{{"candidate_id":1,"match_score":0.85,"reason":"Why it fits."}}],
"guidance":"One short next-step note."}}
Return at most {requested_count} recommendations.

Student request:
{student_query}

Catalogue:
{json.dumps(candidate_records, ensure_ascii=False)}
"""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    response_text = getattr(response, "text", None)
    if not response_text:
        raise RuntimeError("Gemini returned an empty recommendation response.")
    try:
        ai_result = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Gemini returned invalid JSON.") from exc

    valid_rows = {
        candidate_id: row
        for candidate_id, (_, row) in enumerate(candidates.iterrows(), start=1)
    }
    recommendations = ai_result.get("recommendations", [])
    if not isinstance(recommendations, list):
        raise RuntimeError("Gemini returned an invalid recommendations format.")

    results = []
    for item in recommendations:
        if not isinstance(item, dict):
            continue
        try:
            row = valid_rows.get(int(item["candidate_id"]))
            if row is None:
                continue
            record = row.drop(labels=["_retrieval_score"], errors="ignore").to_dict()
            try:
                score = float(item.get("match_score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            record["match_score"] = round(max(0.0, min(1.0, score)), 3)
            record["match_reason"] = str(item.get("reason", "Relevant to your request."))
            record["ai_guidance"] = str(ai_result.get("guidance", ""))
            results.append(record)
        except (KeyError, TypeError, ValueError):
            continue
    return results[:requested_count]
