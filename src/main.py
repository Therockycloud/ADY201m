"""
TopCV Job Scraper — main entry point.

Orchestrates the data collection pipeline:
  1. Scrape job listings from TopCV.vn
  2. Save raw JSON for reproducibility
  3. Persist structured records into a local SQLite database

Usage:
    python main.py

Environment variables (optional):
    MAX_JOBS             Max jobs to scrape (0 = all, default 0)
    PAUSE_BETWEEN_JOBS   Delay in seconds between requests (default 1.5)
    LOG_LEVEL            Logging level (default INFO)
    SQLITE_DB_PATH       Path to SQLite database file

Author: Phạm Hoàng Hải, Phạm Tiến Đạt
Course: ADY201m - FPT University
"""

import logging
import sqlite3
import sys

from utils.database import DB_FILE, count_jobs, create_table, save_jobs
from utils.processors import collect_jobs, save_rawdata

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the full scraping pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("=== TopCV Scraper started ===")

    # Step 1: Collect
    try:
        jobs = collect_jobs()
    except Exception as exc:
        logger.error("Failed to collect jobs: %s", exc)
        sys.exit(1)

    if not jobs:
        logger.warning("No jobs collected. Exiting.")
        return

    logger.info("Collected %d jobs from TopCV.", len(jobs))

    # Step 2: Save raw data
    save_rawdata(jobs)

    # Step 3: Persist to SQLite
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_FILE) as conn:
        create_table(conn)
        save_jobs(conn, jobs)
        total = count_jobs(conn)

    logger.info("Database now contains %d job(s). Path: %s", total, DB_FILE)
    logger.info("=== TopCV Scraper finished ===")


if __name__ == "__main__":
    main()