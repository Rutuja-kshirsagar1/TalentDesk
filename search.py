import re
from functools import lru_cache
from sentence_transformers import SentenceTransformer

ALIASES = {"reactjs": "react", "react.js": "react", "nodejs": "node.js", "js": "javascript",
           "ml": "machine learning", "postgres": "postgresql"}

@lru_cache
def model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts):
    return model().encode(texts, normalize_embeddings=True).astype("float32")

def norm(skill):
    s = str(skill).lower().strip()
    return ALIASES.get(s, s)

def has_skill(text, skill):
    """True only if the skill appears in the resume text as a whole word (Java never matches JavaScript)."""
    skill = str(skill).strip()
    want = norm(skill)
    if not want:
        return False
    if len(want) <= 2:  # C, R, Go: match exact case so "go to market" does not count
        return re.search(rf"(?<!\w){re.escape(skill)}(?![\w+#])", text) is not None
    forms = [want] + [a for a, v in ALIASES.items() if v == want and len(a) > 2]
    low = text.lower()
    return any(re.search(rf"(?<!\w){re.escape(f)}(?![\w+#])", low) for f in forms)

def chunks(text, size=800, step=650):
    return [text[i:i + size] for i in range(0, max(len(text), 1), step)]
