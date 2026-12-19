import re
import numpy as np
from llm import ask
from search import has_skill, embed, chunks

PROMPT = """Read the job description and return JSON with:
required_skills: must-have skills only, one technology or tool per item (split "HTML/CSS" into two), at most 15, no soft skills;
min_experience_years: number, 0 if not stated;
degree_level: minimum degree required: 0 none stated, 1 diploma, 2 bachelor, 3 master, 4 doctorate."""
DEGREES = {
    4: r"ph\.?\s?d|doctor",
    3: r"master|\bm\.?\s?tech\b|\bm\.?\s?e\b|\bmca\b|\bmba\b|\bm\.?\s?sc\b|\bm\.?\s?com\b",
    2: r"bachelor|\bb\.?\s?tech\b|\bb\.?\s?e\b|\bbca\b|\bbba\b|\bb\.?\s?sc\b|\bb\.?\s?com\b",
    1: r"diploma"}
LEVELS = {0: "not stated", 1: "diploma", 2: "bachelor's", 3: "master's", 4: "doctorate"}

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0

def parse_job(description):
    raw = ask(PROMPT, description[:8000], as_json=True)
    skills, seen = [], set()
    for x in raw.get("required_skills") or []:
        x = str(x).strip()
        if x and x.lower() not in seen:
            seen.add(x.lower())
            skills.append(x)
    level = min(max(int(_num(raw.get("degree_level"))), 0), 4)
    return {"skills": skills[:15], "min_exp": _num(raw.get("min_experience_years")), "level": level}

def degree(c):
    text = " ".join(map(str, c.profile.get("education") or [])).lower()
    return max([lvl for lvl, pat in DEGREES.items() if re.search(pat, text)], default=0)

def rank(req, description, people):
    """Score only the candidates passed in. Weights: skills 50, experience 20, education 15, relevance 15.
    A part the job does not ask for is dropped and the rest rescaled to 100."""
    jd = embed(chunks(description))
    rows = []
    for c in people:
        skills = req["skills"]
        matched = [x for x in skills if has_skill(c.raw_text, x)]
        exp = float(c.profile.get("experience_years") or 0)
        sim = float((embed(chunks(c.raw_text)) @ jd.T).max(axis=0).mean())
        parts = {"Text relevance": (15, float(np.clip((sim - 0.2) / 0.5, 0, 1)))}
        if skills:
            parts["Skills"] = (50, len(matched) / len(skills))
        if req["min_exp"]:
            parts["Experience"] = (20, min(exp / req["min_exp"], 1))
        if req["level"]:
            parts["Education"] = (15, min(degree(c) / req["level"], 1))
        total = sum(w for w, _ in parts.values())
        points = {k: 100 * w * v / total for k, (w, v) in parts.items()}
        score = sum(points.values())
        rows.append({"Name": c.profile.get("name") or c.filename, "Email": c.profile.get("email"),
            "Score": round(score, 1), "_raw": score, "Experience": exp,
            "Skills matched": f"{len(matched)} of {len(skills)}" if skills else "n/a",
            "Matching skills": ", ".join(matched),
            "Missing skills": ", ".join(x for x in skills if x not in matched),
            "Summary": c.profile.get("summary"),
            "Points": {k: round(v, 1) for k, v in points.items()}, "_n": len(matched)})
    rows.sort(key=lambda r: (-r["_raw"], -r["_n"], -r["Experience"], str(r["Name"])))
    for n, r in enumerate(rows, 1):
        r["Rank"] = n
    return rows
