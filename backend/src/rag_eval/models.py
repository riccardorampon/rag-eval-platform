from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, ForeignKey, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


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
