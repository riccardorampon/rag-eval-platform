import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, inspect

BACKEND_DIR = Path(__file__).parents[2]


def alembic(url: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND_DIR,
        env={**os.environ, "DATABASE_URL": url},
        check=True,
    )


def test_shared_engine_points_at_test_database(db_engine):
    assert db_engine.url.database == "rag_eval_test"


def test_upgrade_downgrade_roundtrip_and_models_match(create_database):
    url = create_database("rag_eval_test_migrations")
    alembic(url, "upgrade", "head")
    alembic(url, "check")  # models.py == migrations
    alembic(url, "downgrade", "base")
    engine = create_engine(url)
    try:
        assert inspect(engine).get_table_names() == ["alembic_version"]
    finally:
        engine.dispose()
    alembic(url, "upgrade", "head")
