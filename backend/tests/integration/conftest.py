import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import Session

# Before any rag_eval import: rag_eval.db builds its engine from DATABASE_URL at import time.
TEST_URL = make_url(os.environ["DATABASE_URL"]).set(database="rag_eval_test")
os.environ["DATABASE_URL"] = TEST_URL.render_as_string(hide_password=False)

BACKEND_DIR = Path(__file__).parents[2]


@pytest.fixture(scope="session")
def create_database():
    admin = create_engine(TEST_URL.set(database="postgres"), isolation_level="AUTOCOMMIT")

    def create(name: str) -> str:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{name}"'))
        return TEST_URL.set(database=name).render_as_string(hide_password=False)

    yield create
    admin.dispose()


@pytest.fixture(scope="session")
def db_engine(create_database):
    from alembic import command
    from alembic.config import Config

    from rag_eval.db import engine

    # Refuse to touch anything but the test DB (e.g. rag_eval imported before the env swap).
    assert engine.url.database == "rag_eval_test", engine.url.database
    create_database("rag_eval_test")
    command.upgrade(Config(str(BACKEND_DIR / "alembic.ini")), "head")

    from rag_eval.data import load_fixture

    with Session(engine) as s, s.begin():
        load_fixture(s)
    yield engine


@pytest.fixture
def session(db_engine):
    with db_engine.connect() as conn:
        outer = conn.begin()
        s = Session(bind=conn, join_transaction_mode="create_savepoint")
        yield s
        s.close()
        outer.rollback()
