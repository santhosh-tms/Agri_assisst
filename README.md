# AgriAssist — Domain-Restricted Agriculture RAG Chatbot

A small, working, domain-restricted agriculture chatbot: FastAPI backend +
TF-IDF retrieval over a curated ICAR/TNAU-sourced knowledge base + a simple
browser chat UI. Runs fully offline (no API key needed); optionally upgrades
to Claude-generated answers if you add an API key.

## What's included
- **Knowledge base** — `data/processed/agriculture_knowledge.jsonl`: 45 curated,
  hand-written records (crop production, soil, irrigation, fertilizer, pest
  management, disease management, weed management, post-harvest, agri-weather,
  agri-tech), each tagged with category/topic/crop/region and traceable to a
  source in `config/source_registry.json` (ICAR, TNAU).
- **Retrieval** — `src/vector_store.py`: TF-IDF + cosine similarity (scikit-learn).
  Lightweight on purpose — no multi-hundred-MB embedding model to download.
  Swap in `sentence-transformers` + FAISS/Chroma later if you outgrow it; the
  `fit`/`query` interface is designed to stay the same.
- **Scope classifier** — `src/scope_classifier.py`: keyword lexicon per
  `domain_policy.json` category + a retrieval-confidence fallback, so
  off-topic questions (coding, sports, entertainment, trivia, politics, etc.)
  are rejected with the standard message.
- **RAG pipeline** — `src/rag_pipeline.py`: scope check → retrieval →
  confidence check → grounded answer → source citations. Also appends a
  standing safety note whenever a question asks for a specific pesticide/
  fungicide/herbicide dose, per `domain_policy.json`'s `safety_rule`.
- **Two answer modes**
  - `extractive` (default): composes the answer directly from retrieved
    knowledge-base text. No API key, no network call, fully deterministic.
  - `llm` (optional): if `ANTHROPIC_API_KEY` is set and the `anthropic`
    package is installed, sends the retrieved context + the project's strict
    `config/system_prompt.txt` to Claude for a more natural synthesized
    answer — still grounded only in the retrieved context.
- **API + UI** — `app.py` (FastAPI) serves `POST /api/chat`, `GET /api/health`,
  and the chat UI at `/` (`static/index.html`).
- **Evaluation** — `scripts/run_eval.py` runs `data/evaluation/scope_eval.jsonl`
  (20 in/out-of-domain test questions) against the live pipeline.

## Run it

```bash
cd agriassist_rag
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000 and chat. That's it — no vector DB server, no
API key required.

### Optional: grounded LLM answers instead of extractive
```bash
cp .env.example .env      # then fill in ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn app:app --reload
```

### Run the scope evaluation
```bash
python -m scripts.run_eval
```

## Recommended RAG flow (implemented)
```
User question
  -> scope classifier (keyword lexicon + retrieval confidence)
  -> TF-IDF retrieval (top-k, metadata-tagged)
  -> similarity threshold
  -> grounded answer (extractive or Claude, context-only)
  -> citation/source display
```
If scope = false: reject immediately with the standard message.
If retrieval confidence is insufficient: say the information is not
available in the approved knowledge base.
If the question asks for a chemical dose/product: answer from the KB (which
never states doses) and append a standing safety note pointing to KVK/
TNAU/ICAR extension and the product label.

## Important
This is a **curated starter knowledge base, not a complete agronomic
advisory database**. It is intentionally conservative and contains no
pesticide/fungicide/herbicide dosage information anywhere. For product
selection, dosage, or field-specific treatment, always point users to a
current, authoritative, local recommendation.

The source registry prioritizes ICAR and Tamil Nadu Agricultural University
(TNAU) material. Source links are included on every record so the corpus
can be audited and expanded.

## Suggested next steps
- Add more authoritative documents from ICAR, TNAU, state agriculture
  departments, KVKs and other official agricultural institutions
  (`config/source_registry.json` + `data/processed/agriculture_knowledge.jsonl`),
  then rerun `python -m scripts.run_eval` to confirm scope behavior still holds.
- For a much larger corpus (100s–1000s of documents), swap the TF-IDF store
  for `sentence-transformers` embeddings + FAISS/Chroma, and use
  `scripts/prepare_chunks.py` to chunk long source documents before indexing.
- Add conversation memory / multi-turn follow-up handling in `app.py` if you
  want the chatbot to resolve "what about for cotton?" style follow-ups.
