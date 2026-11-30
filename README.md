# Qareera Backend

FastAPI backend for the Qareera AI learning assistant and certification recommender.

## Files
- `main.py`: FastAPI routes (`/chat`, `/recommend`, `/health`)
- `chatbot.py`: Gemini chatbot
- `recommendation_system.py`: recommendation logic based on the supplied Excel workbook
- `courses.csv`: converted copy of the supplied workbook (349 records)

## Run locally
1. Create a Python virtual environment and install dependencies:
   `pip install -r requirements.txt`
2. Set `GEMINI_API_KEY` in your local environment. Do not commit the key.
3. Start the server:
   `uvicorn main:app --reload --host 0.0.0.0 --port 8000`
4. Open `http://127.0.0.1:8000/docs`.

## Render deployment
- Create a **Web Service** connected to this GitHub repository.
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Add environment variable `GEMINI_API_KEY` in Render using a newly generated key.
- Optional: set `GEMINI_MODEL` and `CORS_ORIGINS`.
- Do not upload `.env` or API keys to GitHub.

## API examples

`POST /chat`
```json
{"message": "Explain what Python is to a beginner.", "history": []}
```

`POST /recommend`
```json
{
  "query": "cloud computing fundamentals",
  "organization": "Microsoft",
  "proctored_exam": "no",
  "approved_only": true,
  "top_k": 6
}
```

`GET /health` returns `{"status":"ok"}`.

## Dataset notes
Recommendations use only the columns present in the supplied workbook:
certification name, issuing organization, exam code, proctored-exam information,
official-cert-link field, and approval status. The source workbook does not provide
consistent price, difficulty, or delivery-format fields, so this API does not filter
by those attributes. The `Official Cert Link` column may contain text labels rather
than clickable URLs; check the source before treating every value as a URL.
