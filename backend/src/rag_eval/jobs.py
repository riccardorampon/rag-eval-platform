"""Jobs: enqueue a run, claim it, run its stages with per-item commits, requeue a failure. Process: rag_eval.worker."""

from dataclasses import asdict, fields

from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session

from rag_eval import llm, pipeline
from rag_eval.models import Job, Run, RunResult, Subset, SubsetQuestion
from rag_eval.pipeline import RunConfig


def config_of(run: Run) -> RunConfig:
    return RunConfig(**{f.name: getattr(run, f.name) for f in fields(RunConfig)})


def to_retrieve(session: Session, run: Run) -> list[int]:
    """Subset questions with no `run_results` row for `run`, in subset position order."""
    return list(
        session.scalars(
            select(SubsetQuestion.question_id)
            .where(
                SubsetQuestion.subset_id == run.subset_id,
                ~exists().where(RunResult.run_id == run.id, RunResult.question_id == SubsetQuestion.question_id),
            )
            .order_by(SubsetQuestion.position)
        )
    )


def to_generate(session: Session, run: Run) -> list[RunResult]:
    """The run's rows with no answer yet, in subset position order."""
    return list(
        session.scalars(
            select(RunResult)
            .join(
                SubsetQuestion,
                (SubsetQuestion.subset_id == run.subset_id) & (SubsetQuestion.question_id == RunResult.question_id),
            )
            .where(RunResult.run_id == run.id, RunResult.answer.is_(None))
            .order_by(SubsetQuestion.position)
        )
    )


def enqueue_run(session: Session, client: llm.Client, subset: str, config: RunConfig) -> Job:
    """Check everything, then add a run and its queued job. The caller owns the transaction."""
    subset_id = session.scalar(select(Subset.id).where(Subset.name == subset))
    if subset_id is None:
        raise ValueError(f"no subset named {subset!r}")
    if config.prompt_version not in pipeline.prompt_versions():
        raise ValueError(f"unknown prompt version {config.prompt_version!r}")
    if config.k < 1:
        raise ValueError(f"k must be >= 1, got {config.k}")
    if config.num_ctx < 1:
        raise ValueError(f"num_ctx must be >= 1, got {config.num_ctx}")
    for model, role, message in (
        (config.embedding_model, "embedding", "is not an embedding model"),
        (config.generator, "completion", "is not a generator (chat) model"),
    ):
        caps = llm.capabilities(client, model)
        if caps is None:
            raise ValueError(f"{model} is not pulled; run ollama pull {model}")
        if role not in caps:
            raise ValueError(f"{model} {message}")
    run = Run(subset_id=subset_id, **asdict(config))
    job = Job(kind="run", run=run)
    session.add(job)
    session.flush()
    return job


def claim(session: Session) -> Job | None:
    """The next job, orphaned `running` ones first (the worker lock makes every `running` job an orphan)."""
    job = session.scalar(
        select(Job)
        .where(Job.status.in_(("running", "queued")))
        .order_by((Job.status == "running").desc(), Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if job is None:
        return None
    job.status = "running"
    job.started_at = func.coalesce(Job.started_at, func.now())  # pyright: ignore[reportAttributeAccessIssue]
    session.commit()
    return job


def requeue(session: Session, job_id: int) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise ValueError(f"job {job_id} not found")
    if job.status != "failed":
        raise ValueError(f"job {job_id} is {job.status}, only failed jobs can be retried")
    job.status, job.error, job.finished_at = "queued", None, None
    session.commit()
    return job
