import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/langchain_app",
)

_engine_kwargs: dict = {"pool_pre_ping": True}
if DATABASE_URL.startswith("postgresql"):
    _engine_kwargs["connect_args"] = {"connect_timeout": int(os.getenv("PG_CONNECT_TIMEOUT", "5"))}

engine = create_engine(DATABASE_URL, **_engine_kwargs)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
Base = declarative_base()


def _ensure_column(target_engine, table_name: str, column_name: str, ddl_type: str) -> None:
    inspector = inspect(target_engine)
    if table_name not in inspector.get_table_names():
        return
    existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
    if column_name in existing_cols:
        return
    with target_engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {ddl_type}"))


def init_db(target_engine=None) -> None:
    # Delayed import to avoid circular dependency.
    from db import models  # noqa: F401

    active_engine = target_engine or engine
    Base.metadata.create_all(bind=active_engine)

    # Safe idempotent schema evolution for existing deployments upgrading to P3+
    _ensure_column(active_engine, "parent_chunks", "kb_id", "VARCHAR(64) NOT NULL DEFAULT 'default'")
    _ensure_column(active_engine, "ingestion_jobs", "kb_id", "VARCHAR(64) NOT NULL DEFAULT 'default'")
    _ensure_column(active_engine, "request_telemetry", "user_rating", "INTEGER")
    _ensure_column(active_engine, "request_telemetry", "feedback_comment", "VARCHAR(500)")

    # Seed the default knowledge base if absent
    session_factory = (
        sessionmaker(bind=active_engine, autoflush=False, autocommit=False, expire_on_commit=False)
        if target_engine is not None
        else SessionLocal
    )
    db = session_factory()
    try:
        existing = db.query(models.KnowledgeBase).filter(models.KnowledgeBase.kb_id == "default").first()
        if existing is None:
            db.add(
                models.KnowledgeBase(
                    kb_id="default",
                    name="默认知识库",
                    description="系统默认共享知识库（包含所有默认上传的文档）",
                    owner_username="system",
                    is_public=True,
                )
            )
            db.commit()
    finally:
        db.close()
