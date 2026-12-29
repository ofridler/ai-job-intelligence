"""Apply db/schema.sql to the database in DATABASE_URL.

Usage: uv run python -m scripts.apply_schema
The schema is idempotent, so running this again is safe.
"""

from pathlib import Path

import psycopg

from app.config import get_settings

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def apply_schema(database_url: str) -> None:
    sql = SCHEMA_PATH.read_text()
    # One transaction: either the whole schema applies or nothing does.
    with psycopg.connect(database_url, connect_timeout=5) as conn:
        conn.execute(sql.encode())


def main() -> None:
    # Never print the URL: it carries the password.
    apply_schema(get_settings().database_url.get_secret_value())
    print("schema applied")


if __name__ == "__main__":
    main()
