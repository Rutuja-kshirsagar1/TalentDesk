import os, tempfile
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import create_engine, String, Text, Float, JSON, DateTime
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session

load_dotenv()
URL = os.getenv("DATABASE_URL") or "sqlite:///resumes.db"
args = {}
if os.getenv("DB_CA_CERT") and URL.startswith("mysql"):
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(os.environ["DB_CA_CERT"])
    args = {"ssl": {"ca": f.name}}
engine = create_engine(URL, pool_pre_ping=True, pool_recycle=280, connect_args=args)
LongText = Text().with_variant(LONGTEXT(), "mysql")

class Base(DeclarativeBase):
    pass

class Candidate(Base):
    __tablename__ = "candidates"
    id: Mapped[int] = mapped_column(primary_key=True)
    file_hash: Mapped[str] = mapped_column(String(64), unique=True)
    filename: Mapped[str] = mapped_column(String(255))
    profile: Mapped[dict] = mapped_column(JSON)
    raw_text: Mapped[str] = mapped_column(LongText)
    hr_status: Mapped[str] = mapped_column(String(30), default="Pending review")
    created: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(LongText)
    requirements: Mapped[dict] = mapped_column(JSON)

class Score(Base):
    __tablename__ = "scores"
    job_id: Mapped[int] = mapped_column(primary_key=True)
    candidate_id: Mapped[int] = mapped_column(primary_key=True)
    score: Mapped[float] = mapped_column(Float)
    details: Mapped[dict] = mapped_column(JSON)

Base.metadata.create_all(engine)

def session():
    return Session(engine, expire_on_commit=False)
