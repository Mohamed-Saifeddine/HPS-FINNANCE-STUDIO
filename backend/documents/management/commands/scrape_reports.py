import hashlib
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from django.conf import settings
from django.core.management.base import BaseCommand
from django.utils import timezone

from documents.models import Document, ScrapingLog

BASE_URL = "https://www.hps-worldwide.com/investor-relations/annual-reports"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# Ordered so more specific patterns are checked before more generic ones
# (e.g. "Rapport Financier Annuel" must not be caught by a looser rule first).
TYPE_PATTERNS = [
    (Document.DocumentType.ESG_REPORT, re.compile(r"\bESG\b|\bRSE\b", re.IGNORECASE)),
    (Document.DocumentType.INTERIM_REPORT, re.compile(r"semestriel|interim", re.IGNORECASE)),
    (Document.DocumentType.QUARTERLY_RELEASE, re.compile(r"trimestre|quarterly|r[ée]sultats", re.IGNORECASE)),
    (Document.DocumentType.EARNINGS_PRESENTATION, re.compile(r"presentation", re.IGNORECASE)),
    (Document.DocumentType.PROXY_FORM, re.compile(r"formulaire|vote|procuration|proxy", re.IGNORECASE)),
    (Document.DocumentType.ANNUAL_REPORT, re.compile(r"rapport.*annuel|annual.*report|\bRFA\b", re.IGNORECASE)),
]

YEAR_PATTERN = re.compile(r"(19|20)\d{2}")

# Site-wide footer/noise link that appears on every page, unrelated to reports.
IGNORED_URL_FRAGMENTS = ["hps-inclusion-diversity-charter"]


class Command(BaseCommand):
    help = "Scrape the HPS Worldwide investor-relations reports page and register new documents."

    def add_arguments(self, parser):
        parser.add_argument(
            "--max-pages",
            type=int,
            default=None,
            help="Safety cap on number of pages to visit (default: follow the site's own pager).",
        )

    def handle(self, *args, **options):
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})

        new_documents_found = 0
        status = "success"

        try:
            total_pages = self._detect_total_pages(session)
            if options["max_pages"]:
                total_pages = min(total_pages, options["max_pages"])

            self.stdout.write(f"Detected {total_pages} page(s) to scan.")

            for page_index in range(total_pages):
                entries = self._parse_page(session, page_index)
                for entry in entries:
                    if self._register_document(session, entry):
                        new_documents_found += 1
                    time.sleep(1)  # be polite to the server between PDF downloads
                time.sleep(1)  # be polite to the server between page requests

        except Exception as exc:
            status = f"failed: {exc}"[:255]  # ScrapingLog.status column is limited to 255 chars
            self.stderr.write(self.style.ERROR(f"Scraping run failed: {exc}"))

        ScrapingLog.objects.create(new_documents_found=new_documents_found, status=status)
        self.stdout.write(self.style.SUCCESS(
            f"Done. {new_documents_found} new document(s) registered. Status: {status}"
        ))

    def _detect_total_pages(self, session):
        response = session.get(BASE_URL, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        pager_current = soup.select_one(".pager-current")
        if not pager_current:
            return 1
        match = re.search(r"of\s+(\d+)", pager_current.get_text())
        return int(match.group(1)) if match else 1

    def _parse_page(self, session, page_index):
        url = f"{BASE_URL}?page={page_index}"
        response = session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        entries = []
        seen_titles_on_page = set()

        for link in soup.find_all("a", href=True):
            href = link["href"]
            if ".pdf" not in href.lower():
                continue
            if any(fragment in href for fragment in IGNORED_URL_FRAGMENTS):
                continue

            title = self._find_title_for_link(link)
            if not title:
                continue

            # Each title block contains one (fr) and one (en) link; process the
            # block once per language link, keyed by (title, language) to avoid
            # re-deriving the same title twice from nested containers.
            language = "fr" if "/fr/" in href else "en"
            dedup_key = (title, language)
            if dedup_key in seen_titles_on_page:
                continue
            seen_titles_on_page.add(dedup_key)

            document_type = self._classify(title)
            if document_type is None:
                continue  # not a recognizable report entry, skip

            year_match = YEAR_PATTERN.search(title)
            if not year_match:
                continue  # can't reliably attribute a year, skip rather than guess

            entries.append({
                "title": title,
                "document_type": document_type,
                "language": language,
                "year": int(year_match.group()),
                "url": urljoin(BASE_URL, href),
            })

        return entries

    def _find_title_for_link(self, link):
        """Walk up from a (fr)/(en) Download link to find its sibling title text."""
        container = link
        for _ in range(4):
            container = container.parent
            if container is None:
                return None
            text = container.get_text(" ", strip=True)
            # The immediate title-bearing container has a short text block:
            # "<Title> (fr) Download (en) Download" — not the whole page list.
            if text and len(text) < 150 and "Download" in text:
                title = re.sub(r"\(fr\)|\(en\)|Download", "", text).strip()
                if title:
                    return title
        return None

    def _classify(self, title):
        for document_type, pattern in TYPE_PATTERNS:
            if pattern.search(title):
                return document_type
        return None

    def _register_document(self, session, entry):
        # Cheap pre-check by URL, before spending a download on a file we already have.
        if Document.objects.filter(source_url=entry["url"]).exists():
            return False

        pdf_response = session.get(entry["url"], timeout=60)
        pdf_response.raise_for_status()
        content = pdf_response.content
        sha256 = hashlib.sha256(content).hexdigest()

        if Document.objects.filter(sha256=sha256).exists():
            return False

        year_dir = Path(settings.BASE_DIR).parent / "data" / "raw_pdfs" / str(entry["year"])
        year_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{entry['document_type']}_{entry['language']}_{sha256[:8]}.pdf"
        file_path = year_dir / filename
        file_path.write_bytes(content)

        Document.objects.create(
            year=entry["year"],
            title=entry["title"],
            document_type=entry["document_type"],
            language=entry["language"],
            source_url=entry["url"],
            file_path=str(file_path),
            sha256=sha256,
            status=Document.Status.PENDING,
        )
        self.stdout.write(f"  + [{entry['language']}] {entry['title']} ({entry['year']})")
        return True
