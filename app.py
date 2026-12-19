import io, os, re, tempfile, wave
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="TalentDesk", page_icon="🗂️", layout="wide")
try:  
    os.environ.update({k: v for k, v in st.secrets.items() if isinstance(v, str)})
except Exception:
    pass

from db import Candidate, session
from ingest import ingest, read_text
from llm import transcribe
from matching import parse_job, rank, LEVELS

st.markdown("""<style>
:root {--pen:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='32' height='32'%3E%3Cpath d='M2 30l3-10L21 4q3-2 5 0l2 2q2 2 0 5L12 27z' fill='%23FF6845' stroke='%2317645F' stroke-width='2'/%3E%3Cpath d='M2 30l3-10 7 7z' fill='%2317645F'/%3E%3C/svg%3E") 2 30}
.stApp, .stApp *, [data-baseweb="popover"] * {cursor:var(--pen), auto !important}
.stApp input, .stApp textarea {cursor:var(--pen), text !important}
.stApp {background:radial-gradient(circle at 92% 6%, #ff684526, transparent 32%),
  radial-gradient(circle at 25% 95%, #17645f1f, transparent 38%), #F3EEE8}
h2,h3 {color:#17645F !important}
.hero {background:linear-gradient(120deg,#17645F,#1f7f77,#17645F); background-size:220% 100%;
  border-radius:22px 22px 22px 4px; padding:26px 32px; margin-bottom:22px;
  animation:rise .6s ease backwards, flow 9s ease-in-out infinite}
.hero b {display:block; font-size:2rem; color:#F3EEE8}
.hero span {color:#F3EEE8}
.hero i {display:block; height:5px; width:90px; margin-top:12px; border-radius:9px;
  background:#FF6845; animation:draw 1s .3s ease backwards}
[data-testid="stSidebar"] {background:linear-gradient(170deg,#17645F,#0f4743)}
[data-testid="stSidebar"] :is(p,span,label,h2) {color:#F3EEE8 !important}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; padding:8px 10px;
  border-radius:10px; transition:.25s}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#ffffff1f; transform:translateX(6px)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#ffffff2e;
  box-shadow:inset 4px 0 #FF6845}
[data-testid="stMetric"] {background:#FFFCF8; border-left:6px solid #FF6845; border-radius:16px;
  padding:18px 22px; box-shadow:0 8px 24px #17645f1a; transition:.25s; animation:rise .6s ease backwards}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {animation-delay:.15s}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {animation-delay:.3s}
[data-testid="stMetric"]:hover {transform:translateY(-6px); box-shadow:0 14px 30px #17645f33}
[data-testid="stDataFrame"], [data-testid="stChatMessage"] {animation:rise .5s ease backwards}
[data-testid="stChatMessage"] {background:#FFFCF8; border-radius:16px}
button {transition:.2s !important}
button:hover {transform:translateY(-2px)}
button[kind="primary"] {background:#FF6845 !important; border-color:#FF6845 !important;
  color:#2A120B !important; font-weight:600; border-radius:999px}
button[kind="primary"]:hover {box-shadow:0 8px 20px #ff684566}
[data-testid="stFileUploaderDropzone"] {border:2px dashed #17645F; border-radius:18px;
  background:#FFFCF8; transition:.25s}
[data-testid="stFileUploaderDropzone"]:hover {border-color:#FF6845; transform:scale(1.01)}
@keyframes rise {from {opacity:0; transform:translateY(18px)}}
@keyframes flow {50% {background-position:100% 0}}
@keyframes draw {from {width:0}}
@media (prefers-reduced-motion:reduce) {* {animation:none !important; transition:none !important}}
</style>""", unsafe_allow_html=True)

FIT = [(75, "Strong fit"), (55, "Good fit"), (35, "Partial fit"), (0, "Weak fit")]

def fit(score):
    return next(label for cut, label in FIT if score >= cut)

def run_on(file, fn, *args):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, os.path.basename(file.name))
        with open(path, "wb") as out:
            out.write(file.getvalue())
        return fn(path, *args)


JUNK = {"thank you", "thanks", "thanks for watching", "thank you for watching", "you", "bye",
        "please subscribe", "thank you very much"}

def prepare_wav(data):
    """Boost quiet recordings. Returns (audio, has_voice); has_voice is False for near silence."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() != 2:
                return data, True
            params, frames = w.getparams(), w.readframes(w.getnframes())
    except Exception:
        return data, True
    x = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    peak = float(np.abs(x).max()) if x.size else 0.0
    if peak < 400:
        return data, False
    y = np.clip(x * min(0.9 * 32767 / peak, 20), -32768, 32767).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(y.tobytes())
    return out.getvalue(), True

def add_speech(key):
    audio = st.session_state.get(key)
    if audio is None:
        return
    if audio.size > 25 * 1024 * 1024:
        st.session_state.stt_msg = ("error", "Audio is larger than 25 MB. Please use a shorter recording.")
        return
    data = audio.getvalue()
    if key == "jd_audio":
        data, has_voice = prepare_wav(data)
        if not has_voice:
            st.session_state.stt_msg = ("warning", "Almost no sound was recorded. Speak closer to the microphone, "
                "pick the right microphone in the recorder, and check Windows Settings > System > Sound > Input.")
            return
    try:
        spoken = transcribe(data, audio.name or "speech.wav").strip()
    except Exception as e:
        st.session_state.stt_msg = ("error", f"Speech to text failed: {e}")
        return
    if not spoken or re.sub(r"[^a-z ]", "", spoken.lower()).strip() in JUNK:
        st.session_state.stt_msg = ("warning", "No clear speech was detected, so nothing was added. "
            "Wait a second after pressing record, then speak clearly for a few seconds.")
        return
    st.session_state.jd_text = (st.session_state.get("jd_text", "") + " " + spoken).strip()
    st.session_state.stt_msg = ("success", "Added to the job description. You can edit the text before ranking.")

st.markdown('<div class="hero"><b>Resume screener</b><span>Add a job and resumes to see who fits best</span><i></i></div>',
            unsafe_allow_html=True)
left, right = st.columns(2)
with left:
    title = st.text_input("Job title")
    text = st.text_area("Job description", height=230, key="jd_text")
    st.audio_input("Speak the job description (text is added when you stop)", key="jd_audio",
                   on_change=add_speech, args=("jd_audio",))
    st.file_uploader("Or upload an audio recording", type=["wav", "mp3", "m4a", "ogg", "webm", "flac"],
                     key="jd_audio_file", on_change=add_speech, args=("jd_audio_file",))
    kind, note = st.session_state.pop("stt_msg", (None, None))
    if kind:
        getattr(st, kind)(note)
    jd_file = st.file_uploader("Or upload the job description", type=["pdf", "docx"], key="jd")
with right:
    files = st.file_uploader("Candidate resumes (PDF or DOCX)", type=["pdf", "docx"],
                             accept_multiple_files=True, key="cv")
    st.caption("Cyberathon Technology Pvt. Ltd")

if st.button("Rank candidates", type="primary"):
    if jd_file:
        text = run_on(jd_file, read_text)
    if not files:
        st.warning("Upload at least one resume.")
    elif not title.strip() or not text.strip():
        st.warning("Add a job title and a job description first.")
    else:
        ids, problems, bar = [], [], st.progress(0.0, text="Reading resumes")
        for i, f in enumerate(files, 1):
            try:
                msg, cid = run_on(f, ingest, title.strip())
            except Exception as e:
                msg, cid = f"{f.name}: failed ({e})", None
            if cid is None:
                problems.append(msg)
            elif cid not in ids:
                ids.append(cid)
            bar.progress(i / len(files), text=f"Read {i} of {len(files)} resumes")
        with st.spinner("Ranking candidates"):
            try:
                req = parse_job(text)
            except Exception as e:
                bar.empty()
                st.error(f"Could not read the job description: {e}")
                st.stop()
            with session() as s:
                found = {c.id: c for c in s.query(Candidate).filter(Candidate.id.in_(ids)).all()}
            rows = rank(req, text, [found[i] for i in ids])
        bar.empty()
        st.session_state.result = {"title": title.strip(), "rows": rows, "problems": problems, "req": req}

res = st.session_state.get("result")
if res:
    for msg in res["problems"]:
        st.warning(msg)
    req, rows = res["req"], res["rows"]
    with st.expander("What the screener looked for"):
        st.write(f"**Required skills:** {', '.join(req['skills']) or 'none found'}")
        st.write(f"**Minimum experience:** {req['min_exp'] or 'not stated'} years")
        st.write(f"**Minimum degree:** {LEVELS[req['level']]}")
        st.caption("If this looks wrong, edit the job description and rank again.")
    if not rows:
        st.info("No resume could be ranked.")
    else:
        st.subheader(f"Ranking for {res['title']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Candidates ranked", len(rows))
        m2.metric("Strong fits", sum(r["Score"] >= 75 for r in rows))
        m3.metric("Top score", rows[0]["Score"])
        df = pd.DataFrame(rows)
        df["Fit"] = df["Score"].map(fit)
        cols = ["Rank", "Name", "Email", "Score", "Fit", "Experience", "Skills matched",
                "Matching skills", "Missing skills"]
        st.dataframe(df[cols], hide_index=True, use_container_width=True, column_config={
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "Experience": st.column_config.NumberColumn("Experience (yrs)")})
        st.subheader("Candidate summaries")
        for r in df.to_dict("records"):
            with st.expander(f"#{r['Rank']}  {r['Name']}  ·  {r['Score']}  ·  {r['Fit']}"):
                st.write(r.get("Summary") or "No summary available.")
                st.caption("Score breakdown: " + "  |  ".join(f"{k} {v}" for k, v in r["Points"].items()))
        #st.caption(".")