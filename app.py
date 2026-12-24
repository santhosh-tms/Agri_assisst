from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.rag_pipeline import AgriAssistPipeline

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AgriAssist", description="Domain-restricted agriculture RAG chatbot")
pipeline = AgriAssistPipeline()


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    allowed: bool
    answer: str
    category: str | None
    sources: list[dict]
    mode: str


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "records_loaded": len(pipeline.records),
        "llm_enabled": pipeline.llm_enabled,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    return pipeline.answer(req.message)


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
