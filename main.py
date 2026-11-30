"""Qareera API: Gemini chat + approved certification recommendations."""
import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chatbot import ask_assistant
from recommendation_system import query_database

app = FastAPI(
    title="Qareera AI Learning Assistant API",
    version="1.0.0",
    description="Chat assistant and certification recommendations from the supplied Qareera dataset.",
)

origins_setting = os.getenv("CORS_ORIGINS", "*")
allowed_origins = ["*"] if origins_setting.strip() == "*" else [
    origin.strip() for origin in origins_setting.split(",") if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False if allowed_origins == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    history: list[dict] = Field(default_factory=list)

class ChatResponse(BaseModel):
    response: str

class RecommendationRequest(BaseModel):
    query: str = Field(default="", max_length=1000)
    organization: Optional[str] = None
    proctored_exam: Optional[str] = None
    approved_only: bool = True
    top_k: int = Field(default=6, ge=1, le=50)

@app.get("/")
def root():
    return {"message": "Qareera API is running", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        answer = ask_assistant(request.message, request.history)
        return {"response": answer}
    except Exception as exc:
        # Avoid exposing secrets or internal stack traces to API callers.
        print(f"Chat endpoint error: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=503, detail="Chat service is temporarily unavailable. Check server configuration.")

@app.post("/recommend")
def recommend(request: RecommendationRequest):
    try:
        return query_database(
            query=request.query,
            organization=request.organization,
            proctored_exam=request.proctored_exam,
            approved_only=request.approved_only,
            top_k=request.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        print(f"Recommendation endpoint error: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail="Recommendation service failed. Check the dataset and server logs.")
