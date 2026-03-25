"""
SQLite persistence layer for TopCV job data.

Provides functions to create, insert and query job records stored in a
local SQLite database.  The schema supports salary ranges, experience
requirements, city, job description text, and automatic timestamps.

Author: Phạm Hoàng Hải, Phạm Tiến Đạt
Course: ADY201m - FPT University
"""

import logging
import os
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

# Default database path (can be overridden by env var)
DB_FILE: Path = Path(
    os.getenv(
        "SQLITE_DB_PATH",
        str((Path(__file__).resolve().parents[2] / "data" / "topcv.db").resolve()),
    )
)


# ---------------------------------------------------------------------------
# Schema management
# ---------------------------------------------------------------------------
def create_table(conn: sqlite3.Connection) -> None:
    """Create the ``jobs`` table if it does not exist.

    The schema stores key fields from TopCV job listings including
    salary range, experience requirements, city, and job description.

    Args:
        conn: Active SQLite connection.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id    INTEGER PRIMARY KEY,
            job_title TEXT,
            company   TEXT,
            salary_min REAL,
            salary_max REAL,
            yrs_of_exp_min REAL,
            yrs_of_exp_max REAL,
            job_city  TEXT,
            due_date  TEXT,
            jd        TEXT,
            created_at    TEXT DEFAULT (datetime('now')),
            last_modified TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()
    logger.debug("Table 'jobs' ensured.")


# ---------------------------------------------------------------------------
# CRUD operations
# ---------------------------------------------------------------------------
def save_jobs(conn: sqlite3.Connection, jobs: list[dict]) -> int:
    """Insert or update job records into the ``jobs`` table.

    Uses ``INSERT OR REPLACE`` so duplicate ``job_id`` values are
    overwritten with the latest data.

    Args:
        conn: Active SQLite connection.
        jobs: List of job dictionaries (must contain matching keys).

    Returns:
        Number of rows affected.
    """
    cursor = conn.executemany(
        """
        INSERT OR REPLACE INTO jobs
            (job_id, job_title, company, salary_min, salary_max,
             yrs_of_exp_min, yrs_of_exp_max, job_city, due_date,
             jd, created_at, last_modified)
        VALUES
            (:job_id, :job_title, :company, :salary_min, :salary_max,
             :yrs_of_exp_min, :yrs_of_exp_max, :job_city, :due_date,
             :jd, :created_at, :last_modified)
        """,
        jobs,
    )
    conn.commit()
    logger.info("Saved %d job(s) to database.", cursor.rowcount)
    return cursor.rowcount


def count_jobs(conn: sqlite3.Connection) -> int:
    """Return the total number of rows in the ``jobs`` table."""
    return conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
