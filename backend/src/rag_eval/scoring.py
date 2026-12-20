"""Scoring passes: write one from a stored run, summarize it, print it.

Reads `runs` and `run_results`, never writes them.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_eval import jobs, metrics
from rag_eval.models import Question, Run, RunResult, Score, ScoringPass


def score_run(session: Session, run: Run) -> ScoringPass:
    """Add a pass with every retrieval score of a complete run. The caller owns the transaction."""
    if n := len(jobs.to_retrieve(session, run)):
        raise ValueError(f"run {run.id} is not complete: {n} questions not retrieved")
    if n := len(jobs.to_generate(session, run)):
        raise ValueError(f"run {run.id} is not complete: {n} questions not answered")
    scoring_pass = ScoringPass(run_id=run.id)
    session.add(scoring_pass)
    session.flush()
    loaded = session.execute(
        select(RunResult.question_id, RunResult.passage_ids, Question.relevant_passage_ids)
        .join(Question, Question.id == RunResult.question_id)
        .where(RunResult.run_id == run.id)
    )
    session.add_all(
        Score(scoring_pass_id=scoring_pass.id, question_id=question_id, metric=name, value=value)
        for question_id, ranked, relevant in loaded
        for name, value in metrics.retrieval_scores(ranked, relevant, run.k).items()
    )
    session.flush()
    return scoring_pass
