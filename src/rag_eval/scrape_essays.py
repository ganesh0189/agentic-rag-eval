"""M1 — Scrape Paul Graham essays from paulgraham.com to data/raw/{slug}.txt.

Run: uv run python -m rag_eval.scrape_essays
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://paulgraham.com/"
INDEX_URL = urljoin(BASE_URL, "articles.html")
OUT_DIR = Path("data/raw")
REQUEST_DELAY_SEC = 0.5
USER_AGENT = "agentic-rag-eval/0.1 (educational project)"

# Index-page links that are not essays.
SKIP_LINKS = {"index.html", "articles.html", "rss.html"}


def fetch(url: str) -> str:
    """GET the url and return the response body as text."""
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return resp.text


def get_essay_links(index_html: str) -> list[str]:
    """Parse the articles index page and return a list of relative essay URLs."""
    soup = BeautifulSoup(index_html, "html.parser")
    links: list[str] = []
    seen: set[str] = set()
    for a in soup.find_all("a"):
        href = a.get("href", "")
        if not href.endswith(".html"):
            continue
        if href in SKIP_LINKS:
            continue
        if href.startswith("http"):
            continue
        if href in seen:
            continue
        seen.add(href)
        links.append(href)
    return links


def extract_essay_text(essay_html: str) -> str:
    """Pull the essay body out of PG's messy HTML and return clean text."""
    soup = BeautifulSoup(essay_html, "html.parser")

    # Drop anything that isn't content.
    for tag in soup(["script", "style"]):
        tag.decompose()

    # PG wraps essay text in <font> tags. The largest <font> is the essay body.
    fonts = soup.find_all("font")
    if fonts:
        essay_tag = max(fonts, key=lambda t: len(t.get_text(strip=True)))
    else:
        essay_tag = soup.body or soup

    text = essay_tag.get_text(separator="\n")
    # Collapse runs of 3+ blank lines into a single blank line.
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def slug_from_url(url: str) -> str:
    """'makersschedule.html' -> 'makersschedule'."""
    name = url.rsplit("/", 1)[-1]
    return name[:-5] if name.endswith(".html") else name


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching index: {INDEX_URL}")
    index_html = fetch(INDEX_URL)

    links = get_essay_links(index_html)
    print(f"Found {len(links)} essay links")

    for i, link in enumerate(links, start=1):
        slug = slug_from_url(link)
        out_path = OUT_DIR / f"{slug}.txt"
        if out_path.exists():
            print(f"[{i}/{len(links)}] skip (exists): {slug}")
            continue
        try:
            html = fetch(urljoin(BASE_URL, link))
            text = extract_essay_text(html)
            if len(text) < 200:
                print(f"[{i}/{len(links)}] too short, skipping: {slug}")
                continue
            out_path.write_text(text, encoding="utf-8")
            print(f"[{i}/{len(links)}] saved: {slug} ({len(text)} chars)")
        except Exception as e:
            print(f"[{i}/{len(links)}] FAILED {slug}: {e}")
        time.sleep(REQUEST_DELAY_SEC)


if __name__ == "__main__":
    main()
