from dataclasses import asdict
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, CheckConstraint, DateTime, Dialect, Double, ForeignKey, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from rag_eval.llm import Timings


class Base(DeclarativeBase):
    pass


class TimingsJSON(TypeDecorator[Timings]):
    """`llm.Timings` stored as a JSONB object. Python None is SQL NULL, not JSON null.

    Loading needs every `Timings` field in the stored object: give a new field a `= None` default.
    """

    impl = JSONB(none_as_null=True)
    cache_ok = True

    def process_bind_param(self, value: Timings | None, dialect: Dialect) -> dict[str, Any] | None:
        return None if value is None else asdict(value)

    def process_result_value(self, value: dict[str, Any] | None, dialect: Dialect) -> Timings | None:
        return None if value is None else Timings(**value)


class Passage(Base):
    __tablename__ = "passages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    text: Mapped[str] = mapped_column(Text)


class Embedding(Base):
    __tablename__ = "embeddings"

    model: Mapped[str] = mapped_column(Text, primary_key=True)
    passage_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("passages.id"), primary_key=True)
    embedding: Mapped[list[float]] = mapped_column(Vector())  # no dimension: one table for every model size


class Question(Base):
    __tablename__ = "questions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    relevant_passage_ids: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))


class Subset(Base):
    __tablename__ = "subsets"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SubsetQuestion(Base):
    __tablename__ = "subset_questions"
    __table_args__ = (UniqueConstraint("subset_id", "question_id"),)

    subset_id: Mapped[int] = mapped_column(ForeignKey("subsets.id"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    question_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("questions.id"))


class Run(Base):
    """A fixed config (pipeline.RunConfig, same field names) applied to a subset. Status lives on B4's job row."""

    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    subset_id: Mapped[int] = mapped_column(ForeignKey("subsets.id"))
    embedding_model: Mapped[str] = mapped_column(Text)
    k: Mapped[int]
    generator: Mapped[str] = mapped_column(Text)
    prompt_version: Mapped[str] = mapped_column(Text)
    num_ctx: Mapped[int]
    temperature: Mapped[float] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RunResult(Base):
    """One row per (run, question): the retrieve stage inserts it, the generate stage sets the three nullable fields.

    Retrieval done = row exists; generation done = answer IS NOT NULL.
    """

    __tablename__ = "run_results"
    __table_args__ = (
        CheckConstraint("cardinality(passage_ids) = cardinality(scores)", name="run_results_arrays_same_length"),
        CheckConstraint(
            "(answer IS NULL) = (messages IS NULL) AND (answer IS NULL) = (gen_timings IS NULL)",
            name="run_results_generation_all_or_none",
        ),
    )

    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    question_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("questions.id"), primary_key=True)
    passage_ids: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))  # index = rank - 1
    scores: Mapped[list[float]] = mapped_column(ARRAY(Double))
    embed_timings: Mapped[Timings] = mapped_column(TimingsJSON)
    search_ms: Mapped[float] = mapped_column(Double)
    # None must be SQL NULL, not JSON null, or the all-or-none check fails (TimingsJSON does the same).
    messages: Mapped[list[dict[str, str]] | None] = mapped_column(JSONB(none_as_null=True))
    answer: Mapped[str | None] = mapped_column(Text)
    gen_timings: Mapped[Timings | None] = mapped_column(TimingsJSON)


class Job(Base):
    """Work for the worker (rag_eval.jobs). `stage`, `done`, `total` are for display: the data decides what's left."""

    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint("kind IN ('run')", name="jobs_kind"),
        CheckConstraint("status IN ('queued', 'running', 'done', 'failed')", name="jobs_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(Text)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"))
    status: Mapped[str] = mapped_column(Text, server_default="queued")
    stage: Mapped[str | None] = mapped_column(Text)
    done: Mapped[int] = mapped_column(server_default="0")
    total: Mapped[int] = mapped_column(server_default="0")
    error: Mapped[str | None] = mapped_column(Text)  # full traceback of the failure
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    run: Mapped[Run] = relationship()


class ScoringPass(Base):
    """Metrics computed over a stored run (rag_eval.scoring). Written whole, in one transaction, with its scores."""

    __tablename__ = "scoring_passes"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Score(Base):
    """Quality metrics only; latency is read from `run_results`. The cutoff is in the name (`hit@5`)."""

    __tablename__ = "scores"

    scoring_pass_id: Mapped[int] = mapped_column(ForeignKey("scoring_passes.id"), primary_key=True)
    question_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("questions.id"), primary_key=True)
    metric: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[float | None] = mapped_column(Double)
    details: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
