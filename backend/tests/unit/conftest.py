import os

# Non-routable address: unit tests must never reach a real DB, even when `task` loaded the real .env.
os.environ["DATABASE_URL"] = "postgresql+psycopg://rag:rag@10.255.255.1:5432/rag"
