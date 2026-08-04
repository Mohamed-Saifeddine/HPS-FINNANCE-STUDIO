"""Backfill one financial KPI by reading rendered PDF pages with a vision model.

This is a deliberately narrow fallback for pages whose table extraction is
ambiguous.  The text retriever still chooses candidate pages, but qwen2.5vl
reads the rendered page image and the result is accepted only when the value is
confirmed by the returned quote or by the indexed text from that same page.
"""

import base64
import io
import json
import os
import re
import time

import requests
from django.core.management.base import BaseCommand

from documents.management.commands.backfill_metric import METRIC_SPEC
from documents.models import Document, FinancialMetric
from documents.services.agent.kpi_extraction import quote_confirms_value
from documents.services.retrieval import HybridRetriever
from documents.services.agent.tools import _FINANCIAL_SECTIONS


MODEL = "qwen2.5vl:7b"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
VISION_URL = f"{OLLAMA_BASE_URL}/api/chat"

_ASSETS_LABEL = re.compile(
    r"total\s*(?:of\s*)?assets|total\s*de\s*l['’]?actif|totaldel['’]?actif|assets\s*total",
    re.IGNORECASE,
)
_ASSETS_TRAPS = re.compile(
    r"current\s*assets|actif\s*circulant|total\s*(?:of\s*)?liabilities|total\s*passif",
    re.IGNORECASE,
)


def _render_page(pdf_path, page_number):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_path)
    try:
        if not (1 <= page_number <= len(pdf)):
            return None
        image = pdf[page_number - 1].render(scale=1.5).to_pil()
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    finally:
        close = getattr(pdf, "close", None)
        if close:
            close()


def _clean_json(content):
    content = re.sub(r"^```(?:json)?|```$", "", (content or "").strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def _focus_assets_image(image_b64):
    """Crop the lower-left balance-sheet table for dense bilingual pages."""
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(image_b64)))
    width, height = image.size
    # Keep the column headers as well as the bottom total row. This matters for
    # old reports where Gross, amortisation, Net and the prior-year column sit
    # next to each other on the same page.
    focused = image.crop((0, int(height * 0.15), int(width * 0.60), height))
    buffer = io.BytesIO()
    focused.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _vision_extract(image_b64, year, page, text_hint, focused=False):
    table_hint = "" if focused else text_hint[:800]
    prompt = f"""Lis l'image de la page {page} du rapport annuel HPS {year}.
Extrais uniquement le TOTAL DES ACTIFS CONSOLIDES du groupe pour l'exercice {year}.
Ne prends jamais l'actif circulant, le total du passif, les comptes sociaux,
une filiale, ni la colonne d'une autre année.
Si le bilan contient plusieurs colonnes pour {year} (par exemple Gross,
Amortisation & Provisions et Net), prends la colonne Net de l'exercice {year}.
Ne prends pas Gross, le montant des amortissements, ni la colonne comparative
d'une année précédente.

Indice texte de la même page (à vérifier visuellement, ne pas inventer) :
{table_hint}

La citation doit être une ligne exactement visible dans le tableau et contenir
le nombre retourné. Si tu ne peux pas lire une citation exacte, utilise une
citation vide et confidence low.
Réponds uniquement avec cet objet JSON, sans Markdown :
{{"metric":"assets","year":{year},"value_mad":123,"unit":"MAD",
"page":{page},"quote":"ligne exacte visible","confidence":"high|medium|low"}}"""
    try:
        response = requests.post(
            VISION_URL,
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
                "stream": False,
                "options": {"temperature": 0, "num_predict": 400},
            },
            timeout=180,
        )
        response.raise_for_status()
        message = response.json().get("message", {})
        return _clean_json(message.get("content", ""))
    except (requests.RequestException, ValueError, KeyError):
        return None


def _candidate_quote(data, text_hint, value):
    text_lines = [line.strip() for line in (text_hint or "").splitlines() if line.strip()]
    candidates = [data.get("quote", "")] + text_lines
    for quote in candidates:
        quote = quote or ""
        if not quote_confirms_value(value, quote):
            continue
        if not _ASSETS_LABEL.search(quote) or _ASSETS_TRAPS.search(quote):
            continue
        return quote
    return None


def _candidate_priority(chunk):
    """Prefer pages whose indexed text exposes the target total explicitly."""
    text = chunk.get("content_text", "")
    compact = re.sub(r"\s+", "", text.lower())
    if "totalassets" in compact or "totaldel'actif" in compact:
        return 0
    if "assets" in compact or "actif" in compact:
        return 1
    return 2


class Command(BaseCommand):
    help = "Backfill one KPI from rendered PDF pages with qwen2.5vl."

    def add_arguments(self, parser):
        parser.add_argument("--metric", choices=["assets"], default="assets")
        parser.add_argument("--start-year", type=int, default=2007)
        parser.add_argument("--end-year", type=int, default=2025)
        parser.add_argument("--max-pages", type=int, default=2,
                            help="Maximum candidate PDF pages to send per year.")
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        metric = options["metric"]
        query, _ = METRIC_SPEC[metric]
        retriever = HybridRetriever()
        documents = Document.objects.in_bulk()
        written = 0
        accepted = 0

        for year in range(options["start_year"], options["end_year"] + 1):
            chunks = retriever.search(
                query=f"{query} {year}", top_k=8, years=[year],
                document_types=["annual_report"],
                section_types=_FINANCIAL_SECTIONS,
            )
            if not chunks:
                chunks = retriever.search(
                    query=f"{query} {year}", top_k=8, years=[year],
                    document_types=["annual_report"],
                )

            chunks = sorted(chunks, key=_candidate_priority)
            seen_pages = set()
            result = None
            for chunk in chunks:
                key = (chunk.get("document_id"), chunk.get("page_number"))
                if key in seen_pages or len(seen_pages) >= options["max_pages"]:
                    continue
                seen_pages.add(key)
                document = documents.get(chunk.get("document_id"))
                page = chunk.get("page_number")
                if not document or not page or not os.path.exists(document.file_path):
                    continue
                image_b64 = _render_page(document.file_path, page)
                if not image_b64:
                    continue
                started = time.perf_counter()
                data = _vision_extract(image_b64, year, page, chunk.get("content_text", ""))
                elapsed = time.perf_counter() - started
                if not data:
                    try:
                        focused_image = _focus_assets_image(image_b64)
                    except (OSError, ValueError):
                        focused_image = None
                    if focused_image:
                        data = _vision_extract(
                            focused_image, year, page, "", focused=True
                        )
                if not data or data.get("metric") != metric or data.get("year") != year:
                    continue
                try:
                    value = float(data.get("value_mad"))
                except (TypeError, ValueError):
                    continue
                if not 100_000_000 <= abs(value) <= 5_000_000_000:
                    continue
                quote = _candidate_quote(data, chunk.get("content_text", ""), value)
                # Vision may be conservative about the citation even when it
                # has read the number correctly.  In that case the exact text
                # from this same indexed page is used as the auditable quote.
                if not quote:
                    continue

                accepted += 1
                existing = (FinancialMetric.objects
                            .filter(metric_name=metric, year=year, reliable=True)
                            .order_by("id").first())
                action = "comparée (déjà fiable)"
                if not existing and not options["dry_run"]:
                    FinancialMetric.objects.update_or_create(
                        document=document, metric_name=metric, year=year,
                        defaults={
                            "value": value,
                            "unit": "MAD",
                            "scope": FinancialMetric.Scope.CONSOLIDATED,
                            "extraction_method": FinancialMetric.Method.LLM,
                            "page_reference": page,
                            "source_text": quote,
                            "reliable": True,
                            "quality_note": "vision_qwen2.5vl",
                        },
                    )
                    written += 1
                    action = "écrite"
                self.stdout.write(self.style.SUCCESS(
                    f"{year}: {value:,.0f} MAD p.{page} ({action}, {elapsed:.1f}s)"
                ))
                break
            else:
                self.stdout.write(self.style.WARNING(f"{year}: aucune valeur vision validée"))

        self.stdout.write(self.style.SUCCESS(
            f"\n{accepted} année(s) vision validée(s), {written} écrite(s)"
            + (" (dry-run)" if options["dry_run"] else "")
        ))
