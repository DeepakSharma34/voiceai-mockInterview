from pathlib import Path
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base

DB_DIR = Path(__file__).resolve().parent.parent / "data"
DB_DIR.mkdir(exist_ok=True)
DATABASE_URL = f"sqlite:///{DB_DIR / 'interview.db'}"

# check_same_thread=False needed because FastAPI may access the DB from
# different threads (SQLite specific requirement).
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def _ensure_sqlite_columns():
    """Apply lightweight additive column migrations for existing SQLite DBs."""
    inspector = inspect(engine)
    if "sessions" not in inspector.get_table_names():
        return

    existing_columns = {col["name"] for col in inspector.get_columns("sessions")}
    if "coverage_summary" not in existing_columns:
        with engine.begin() as conn:
            conn.execute(
                text("ALTER TABLE sessions ADD COLUMN coverage_summary TEXT DEFAULT ''")
            )


def init_db():
    """Create all tables if they don't already exist. Call once at startup."""
    import backend.models  # noqa: F401  (registers models on Base before create_all)
    Base.metadata.create_all(bind=engine)
    _ensure_sqlite_columns()


def get_db():
    """FastAPI dependency: yields a DB session, closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()