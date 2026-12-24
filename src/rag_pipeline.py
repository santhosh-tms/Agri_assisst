"""
AgriAssist RAG pipeline.

Flow (matches README.md "Recommended RAG flow"):
  question -> scope classifier -> metadata-filtered retrieval ->
  similarity threshold -> grounded answer -> citation/source display

Two generation modes:
  - "extractive" (default, no API key needed): composes the answer directly
    from the retrieved knowledge-base text. Fully offline and deterministic.
  - "llm" (optional): if ANTHROPIC_API_KEY is set, sends the retrieved
    context + the project's strict system prompt to Claude for a more
    natural, synthesized answer that is still grounded only in that context.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .scope_classifier import classify, is_chemical_dosage_request
from .vector_store import TfidfVectorStore, load_jsonl

BASE_DIR = Path(__file__).resolve().parent.parent
KB_PATH = BASE_DIR / "data" / "processed" / "agriculture_knowledge.jsonl"
POLICY_PATH = BASE_DIR / "config" / "domain_policy.json"
SYSTEM_PROMPT_PATH = BASE_DIR / "config" / "system_prompt.txt"
SOURCE_REGISTRY_PATH = BASE_DIR / "config" / "source_registry.json"

SAFETY_NOTE = (
    "Note: I can't give specific pesticide/fungicide/herbicide doses, product "
    "names or waiting periods here. Please confirm the current recommendation "
    "with your local Krishi Vigyan Kendra (KVK), TNAU/ICAR extension office, or "
    "the product label before applying anything."
)


class AgriAssistPipeline:
    def __init__(self) -> None:
        self.records = load_jsonl(KB_PATH)
        self.store = TfidfVectorStore()
        self.store.fit(self.records)

        with open(POLICY_PATH, encoding="utf-8") as f:
            self.policy = json.load(f)
        with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
            self.system_prompt = f.read()
        with open(SOURCE_REGISTRY_PATH, encoding="utf-8") as f:
            self.sources_by_id = {s["source_id"]: s for s in json.load(f)}

        self.default_rejection = self.policy["default_rejection"]
        self.llm_enabled = bool(os.environ.get("ANTHROPIC_API_KEY"))

    # ---------------------------------------------------------------- #
    def answer(self, question: str, top_k: int = 4) -> dict[str, Any]:
        question = question.strip()
        if not question:
            return {
                "allowed": False,
                "answer": "Please type a question about agriculture (crops, soil, irrigation, fertilizer, pests, diseases, weeds, post-harvest, weather or agri-tech).",
                "category": None,
                "sources": [],
                "mode": "none",
            }

        retrieved = self.store.query(question, top_k=top_k)
        top_score = retrieved[0].score if retrieved else 0.0

        scope = classify(question, top_score)
        if not scope["allowed"]:
            return {
                "allowed": False,
                "answer": self.default_rejection,
                "category": None,
                "sources": [],
                "mode": "rejected",
            }

        # Retrieval confidence check (even if keyword-allowed, require some
        # supporting context before answering from the knowledge base).
        useful = [r for r in retrieved if r.score >= 0.06]
        if not useful:
            return {
                "allowed": True,
                "answer": "That's within agriculture, but I don't have that in the approved knowledge base yet. Please check TNAU Agritech Portal or ICAR resources, or ask about crop production, soil, irrigation, fertilizer, pests, diseases, weeds, post-harvest handling, agri-weather or agri-tech.",
                "category": scope["category"],
                "sources": [],
                "mode": "insufficient_context",
            }

        context_records = [r.record for r in useful]
        sources = self._collect_sources(context_records)

        if self.llm_enabled:
            answer_text, mode = self._generate_llm(question, context_records), "llm"
        else:
            answer_text, mode = self._generate_extractive(context_records), "extractive"

        if is_chemical_dosage_request(question):
            answer_text = f"{answer_text}\n\n{SAFETY_NOTE}"

        return {
            "allowed": True,
            "answer": answer_text,
            "category": context_records[0].get("category", scope["category"]),
            "sources": sources,
            "mode": mode,
        }

    # ---------------------------------------------------------------- #
    def _collect_sources(self, records: list[dict[str, Any]]) -> list[dict[str, str]]:
        seen = set()
        out = []
        for r in records:
            sid = r.get("source_id")
            if sid in seen:
                continue
            seen.add(sid)
            src = self.sources_by_id.get(sid)
            if src:
                out.append({
                    "organization": src["organization"],
                    "title": src["title"],
                    "url": src["url"],
                })
        return out

    def _generate_extractive(self, records: list[dict[str, Any]]) -> str:
        lines = []
        for r in records:
            lines.append(f"- {r['text']}")
        return "\n".join(lines)

    def _generate_llm(self, question: str, records: list[dict[str, Any]]) -> str:
        try:
            import anthropic
        except ImportError:
            return self._generate_extractive(records)

        context_block = "\n\n".join(
            f"[{i+1}] ({r.get('category')}/{r.get('topic')}) {r['text']}"
            for i, r in enumerate(records)
        )
        user_msg = (
            f"Approved knowledge-base context:\n{context_block}\n\n"
            f"Farmer/student question: {question}\n\n"
            "Answer using ONLY the context above, following the SCOPE, GROUNDING, "
            "SAFETY and STYLE rules in your system prompt."
        )
        try:
            client = anthropic.Anthropic()
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=500,
                system=self.system_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
            return "\n".join(parts).strip() or self._generate_extractive(records)
        except Exception:
            # Never fail the request just because the LLM call had an issue —
            # fall back to the grounded extractive answer.
            return self._generate_extractive(records)
