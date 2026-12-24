"""
Scope classifier for AgriAssist.

Two signals combine to decide whether a question is in-domain:
1. Keyword/category lexicon match against config/domain_policy.json categories.
2. Retrieval confidence — the top TF-IDF similarity score from the vector store.

A question only needs to pass ONE of the two signals to be treated as in-scope,
but very low retrieval confidence with no keyword match is rejected even if a
stray word overlaps the corpus, keeping false-positives low.
"""
from __future__ import annotations

import re

# Category -> representative keywords/synonyms (English + a few common Tamil
# transliterations farmers/students actually type).
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "crop_production": [
        "crop", "cultivat", "sow", "sowing", "plant", "variety", "varieties",
        "rice", "paddy", "cotton", "sugarcane", "groundnut", "maize", "corn",
        "pulses", "millet", "ragi", "cumbu", "cholam", "harvest", "yield",
        "sri", "seed", "seedling", "rotation",
    ],
    "soil": ["soil", "fertility", "organic matter", "erosion", "ph ", "soil health"],
    "irrigation": ["irrigat", "drip", "sprinkler", "water manage", "watering", "moisture"],
    "fertilizer": ["fertiliz", "fertilis", "npk", "nutrient", "manure", "compost", "urea", "micronutrient"],
    "pest_management": ["pest", "insect", "ipm", "integrated pest", "trap", "bollworm"],
    "disease_management": ["disease", "fungus", "fungal", "blight", "blast", "wilt", "virus", "bacterial"],
    "weed_management": ["weed", "herbicide", "mulch"],
    "post_harvest": ["post-harvest", "post harvest", "storage", "drying", "grading", "spoilage"],
    "weather_agriculture": ["monsoon", "rainfall", "weather", "climate", "agrometeorolog", "agro-climatic"],
    "agricultural_technology": [
        "precision farming", "drone", "remote sensing", "gis", "iot", "sensor",
        "mechaniz", "smart farming", "technology",
    ],
}

# Whole-message triggers that make something obviously off-topic even if a
# stray agri word appears elsewhere in a longer message.
OFF_TOPIC_HINTS = [
    "python", "javascript", "java ", "code", "program", "algorithm",
    "cricket", "football", "movie", "song", "actor", "celebrity",
    "election", "politic", "stock", "cryptocurrency", "bitcoin",
    "relationship", "dating", "capital of", "joke",
]


def keyword_category(question: str) -> str | None:
    q = question.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return category
    return None


def looks_off_topic(question: str) -> bool:
    q = question.lower()
    return any(hint in q for hint in OFF_TOPIC_HINTS)


def classify(question: str, top_retrieval_score: float, score_threshold: float = 0.12) -> dict:
    """Returns {"allowed": bool, "category": str|None, "reason": str}."""
    kw_category = keyword_category(question)
    off_topic = looks_off_topic(question)

    if kw_category and not off_topic:
        return {"allowed": True, "category": kw_category, "reason": "keyword_match"}

    if not off_topic and top_retrieval_score >= score_threshold:
        return {"allowed": True, "category": kw_category, "reason": "retrieval_confidence"}

    return {"allowed": False, "category": None, "reason": "out_of_domain"}


CHEMICAL_DOSAGE_PATTERN = re.compile(
    r"\b(dose|dosage|ml/l|ml per|g/l|gram per|spray rate|how much (pesticide|fungicide|herbicide|insecticide)|"
    r"which (pesticide|fungicide|herbicide|insecticide|product|brand))\b",
    re.IGNORECASE,
)


def is_chemical_dosage_request(question: str) -> bool:
    return bool(CHEMICAL_DOSAGE_PATTERN.search(question))
