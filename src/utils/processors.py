"""
Web scraper for TopCV.vn job listings.

This module provides functions to collect IT job data from TopCV,
Vietnam's leading job recruitment platform. It uses BeautifulSoup
for HTML parsing and supports configurable request parameters.

Author: Phạm Hoàng Hải, Phạm Tiến Đạt
Course: ADY201m - FPT University
"""

import json
import logging
import os
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_URL = "https://www.topcv.vn"
LIST_URL = f"{BASE_URL}/viec-lam"
RAWDATA_DIR = (Path(__file__).resolve().parent.parent / "rawdata").resolve()
RAWDATA_FILE = RAWDATA_DIR / "jobs.json"

MAX_JOBS = int(os.getenv("MAX_JOBS", "0"))          # 0 = unlimited
PAUSE = float(os.getenv("PAUSE_BETWEEN_JOBS", "1.5"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}


def send_request(url: str, retries: int = 3, timeout: int = 15) -> str:
    """Send an HTTP GET request with retry logic.

    Args:
        url: Target URL.
        retries: Number of retry attempts on failure.
        timeout: Request timeout in seconds.

    Returns:
        Raw HTML text of the response.

    Raises:
        requests.HTTPError: If all retries are exhausted.
    """
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers=HEADERS, timeout=timeout)
            response.raise_for_status()
            logger.debug("GET %s -> %s", url, response.status_code)
            return response.text
        except requests.RequestException as exc:
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)  # exponential back-off
            else:
                raise


# ---------------------------------------------------------------------------
# Parsing & Collection
# ---------------------------------------------------------------------------
def parse_job_card(card, base_url: str = BASE_URL) -> dict:
    """Extract job information from a single HTML job card element.

    Args:
        card: BeautifulSoup element representing one job card.
        base_url: Base URL for constructing absolute links.

    Returns:
        Dictionary with keys: title, company, location, salary, url.
    """
    title_tag = card.select_one("h3 a[href]")
    company_tag = card.select_one("span.company-name")
    location_tag = card.select_one("span.address")
    salary_tag = card.select_one("span.salary")

    link = ""
    if title_tag and title_tag.get("href"):
        link = urljoin(base_url, title_tag["href"].split("?")[0])

    return {
        "title": title_tag.get_text(strip=True) if title_tag else "",
        "company": company_tag.get_text(strip=True) if company_tag else "",
        "location": location_tag.get_text(strip=True) if location_tag else "",
        "salary": salary_tag.get_text(strip=True) if salary_tag else "",
        "url": link,
    }


def collect_jobs(url: str = LIST_URL) -> list[dict]:
    """Scrape the TopCV job listing page and return structured data.

    Args:
        url: URL of the job listing page.

    Returns:
        List of job dictionaries.
    """
    logger.info("Fetching job listings from %s", url)
    html = send_request(url)
    soup = BeautifulSoup(html, "html.parser")
    cards = soup.select("div.job-item-2")
    logger.info("Found %d job cards on page", len(cards))

    jobs: list[dict] = []
    for i, card in enumerate(cards):
        if MAX_JOBS and i >= MAX_JOBS:
            logger.info("Reached MAX_JOBS=%d, stopping.", MAX_JOBS)
            break
        job = parse_job_card(card)
        jobs.append(job)
        if PAUSE and i < len(cards) - 1:
            time.sleep(PAUSE)

    logger.info("Collected %d jobs total", len(jobs))
    return jobs


# ---------------------------------------------------------------------------
# Raw data persistence
# ---------------------------------------------------------------------------
def save_rawdata(jobs: list[dict]) -> Path:
    """Save raw scraped data to a JSON file for reproducibility.

    Args:
        jobs: List of job dictionaries.

    Returns:
        Path to the saved JSON file.
    """
    RAWDATA_DIR.mkdir(parents=True, exist_ok=True)
    with RAWDATA_FILE.open("w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)
    logger.info("Raw data saved to %s (%d records)", RAWDATA_FILE, len(jobs))
    return RAWDATA_FILE


# ---------------------------------------------------------------------------
# Standalone usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    jobs = collect_jobs()
    save_rawdata(jobs)
    for job in jobs:
        print(f"{job['title']} | {job['company']} | {job['salary']}")
