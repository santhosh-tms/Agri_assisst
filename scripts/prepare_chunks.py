import json
from pathlib import Path

INPUT = Path("data/processed/agriculture_knowledge.jsonl")
OUTPUT = Path("data/processed/chunks.jsonl")

def split_words(text, max_words=180, overlap=25):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with INPUT.open(encoding="utf-8") as src, OUTPUT.open("w", encoding="utf-8") as dst:
    for record in src:
        record = json.loads(record)
        parts = split_words(record["text"])
        for idx, text in enumerate(parts):
            out = {
                **record,
                "chunk_id": f'{record["id"]}_chunk_{idx:03d}',
                "text": text
            }
            dst.write(json.dumps(out, ensure_ascii=False) + "\n")

print(f"Created {OUTPUT}")
