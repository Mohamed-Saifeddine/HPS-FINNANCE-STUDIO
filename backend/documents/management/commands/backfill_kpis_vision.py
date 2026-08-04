"""Backfill raw financial KPIs with page-image verification.

The text extractor remains the first source of truth. This command is an
offline recovery pass for years with no reliable row: it retrieves candidate
financial-statement pages, sends each rendered page to qwen2.5vl, then accepts
the result only when the same page contains the requested label and value.
Derived indicators (EBITDA when computed, margins, ROA/ROE, net debt and
working capital) are intentionally left to ``compute_ratios``.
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
from documents.management.commands.clean_kpis import BANDS
from documents.models import Document, FinancialMetric
from documents.services.agent.kpi_extraction import quote_confirms_value
from documents.services.agent.tools import _FINANCIAL_SECTIONS
from documents.services.retrieval import HybridRetriever


MODEL = "qwen2.5vl:7b"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
VISION_URL = f"{OLLAMA_BASE_URL}/api/chat"

RAW_METRICS = [
    "revenue", "net_income", "ebit", "depreciation_amortization",
    "liabilities", "equity", "cash_flow", "cash", "current_assets",
    "current_liabilities", "retained_earnings",
]

VISION_BANDS = {
    **BANDS,
    "depreciation_amortization": (1_000_000, 600_000_000),
}

# The requested label must be visible in the same source line as the value.
# These patterns deliberately describe the accounting concept, not merely a
# generic word such as "assets" or "cash".
LABELS = {
    "revenue": re.compile(r"chiffre\s*d['’]?affaires|turnover|total\s*revenue|revenue|sales", re.I),
    "net_income": re.compile(r"résultat\s*net|resultat\s*net|net\s*income|net\s*profit|net\s*earnings", re.I),
    "ebit": re.compile(r"résultat\s*d['’]?exploitation|resultat\s*d['’]?exploitation|operating\s*profit|operating\s*income", re.I),
    "depreciation_amortization": re.compile(r"dotations?.*(amortissement|exploitation)|depreciation|amortization", re.I),
    "liabilities": re.compile(r"dettes?\s*(financi[eè]res?|totales?)|financial\s*debt|total\s*debt|borrowings?|emprunts?", re.I),
    "equity": re.compile(r"capitaux\s*propres|total\s*equity|shareholders?['’]?\s*equity|stockholders?['’]?\s*equity", re.I),
    "cash_flow": re.compile(r"flux\s*de\s*tr[eé]sorerie|cash\s*flow|net\s*cash.*operat|operating\s*activities", re.I),
    "cash": re.compile(r"tr[eé]sorerie\s*(et|and|&)?\s*[eé]quivalents?|cash\s*(and|&)?\s*cash\s*equivalents?|disponibilit[eé]s", re.I),
    "current_assets": re.compile(r"actif\s*circulant|current\s*assets", re.I),
    "current_liabilities": re.compile(r"passif\s*circulant|current\s*liabilities", re.I),
    "retained_earnings": re.compile(r"r[eé]serves?|retained\s*earnings|report\s*[aà]\s*nouveau", re.I),
}

TRAPS = {
    "revenue": re.compile(r"of\s*which|dont\b|recurring|r[eé]current", re.I),
    "net_income": re.compile(r"résultat\s*d['’]?exploitation|resultat\s*d['’]?exploitation|operating\s*profit|r[eé]sultat\s*courant", re.I),
    "ebit": re.compile(r"produits?\s*d['’]?exploitation|operating\s*revenue|net\s*income|r[eé]sultat\s*net|r[eé]sultat\s*courant", re.I),
    "liabilities": re.compile(r"total\s*(du\s*)?passif|total\s*liabilities|passif\s*circulant|current\s*liabilities|r[eé]serves?|capitaux\s*propres", re.I),
    "equity": re.compile(r"total\s*(du\s*)?passif|total\s*liabilities", re.I),
    "cash_flow": re.compile(r"capacit[eé]s?\s*d['’]?autofinancement|fonds\s*de\s*roulement|r[eé]sultat\s*net", re.I),
    "cash": re.compile(r"flux\s*de\s*tr[eé]sorerie|cash\s*flow|actif\s*circulant|current\s*assets", re.I),
    "current_assets": re.compile(r"total\s*(du\s*)?passif|total\s*liabilities|actif\s*immobilis[eé]|fixed\s*assets", re.I),
    "current_liabilities": re.compile(r"total\s*(de\s*)?l['’]?actif|total\s*assets|dettes?\s*financi[eè]res?|emprunts?", re.I),
    "retained_earnings": re.compile(r"r[eé]sultat\s*net\s*de\s*l['’]?exercice|net\s*income|total\s*(des\s*)?capitaux\s*propres|total\s*equity", re.I),
}

REQUIRED_LABELS = {
    "cash_flow": LABELS["cash_flow"],
    "current_assets": LABELS["current_assets"],
    "current_liabilities": LABELS["current_liabilities"],
    "cash": LABELS["cash"],
}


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


def _vision_extract(image_b64, metric, year, page, description, text_hint):
    prompt = f"""Lis l'image de la page {page} du rapport annuel HPS {year}.
Extrais uniquement l'indicateur financier `{metric}` pour l'exercice {year},
au niveau consolidé du groupe HPS.

Définition exacte : {description}

Règles strictes :
- prends uniquement la ligne qui porte explicitement ce concept ;
- ne prends pas une sous-ligne, une variation en pourcentage, une autre année,
  une filiale, des comptes sociaux ou une valeur comparative ;
- pour un tableau avec plusieurs colonnes, prends la valeur de l'exercice {year}
  et la colonne Net/Total appropriée, pas Gross ou une colonne précédente ;
- si la ligne ou la valeur n'est pas lisible avec certitude, retourne value_mad null ;
- la citation doit être une ligne exacte visible contenant le nombre retourné.

Indice texte de cette même page, à vérifier dans l'image :
{text_hint[:700]}

Réponds uniquement avec ce JSON, sans Markdown :
{{"metric":"{metric}","year":{year},"value_mad":123,"unit":"MAD",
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
        return _clean_json(response.json().get("message", {}).get("content", ""))
    except (requests.RequestException, ValueError, KeyError):
        return None


def _quote_sign_confirms(value, quote):
    if value >= 0:
        return True
    return bool(re.search(r"-|\(|\bperte\b|\bloss\b|\bnegative\b", quote or "", re.I))


def _candidate_quote(metric, data, text_hint):
    lines = [line.strip() for line in (text_hint or "").splitlines() if line.strip()]
    candidates = [data.get("quote", "")] + lines
    label = LABELS[metric]
    trap = TRAPS.get(metric)
    required = REQUIRED_LABELS.get(metric)
    try:
        value = float(data.get("value_mad"))
    except (TypeError, ValueError):
        return None
    for quote in candidates:
        if not quote_confirms_value(value, quote) or not _quote_sign_confirms(value, quote):
            continue
        if not label.search(quote) or (trap and trap.search(quote)):
            continue
        if required and not required.search(quote):
            continue
        if re.search(r"\beuros?\b|\bEUR\b|€|\bUSD\b|\bdollars?\b|\$", quote, re.I):
            continue
        return quote
    return None


def _candidate_priority(metric, chunk):
    text = chunk.get("content_text", "")
    label = LABELS[metric]
    if label.search(text):
        return 0
    return 1


class Command(BaseCommand):
    help = "Backfill missing raw financial KPIs from PDF page images with qwen2.5vl."

    def add_arguments(self, parser):
        parser.add_argument("--metric", choices=RAW_METRICS + ["all"], default="all")
        parser.add_argument("--start-year", type=int, default=2007)
        parser.add_argument("--end-year", type=int, default=2025)
        parser.add_argument("--max-pages", type=int, default=3)
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        metrics = RAW_METRICS if options["metric"] == "all" else [options["metric"]]
        retriever = HybridRetriever()
        documents = Document.objects.in_bulk()
        years = range(options["start_year"], options["end_year"] + 1)
        total_written = 0
        total_accepted = 0

        for metric in metrics:
            query, description = METRIC_SPEC[metric]
            written = 0
            accepted = 0
            self.stdout.write(self.style.HTTP_INFO(f"\n=== {metric} ==="))
            for year in years:
                if FinancialMetric.objects.filter(
                    metric_name=metric, year=year, reliable=True
                ).exists():
                    self.stdout.write(f"{year}: déjà fiable, conservée")
                    continue

                chunks = retriever.search(
                    query=f"{query} {year}", top_k=12, years=[year],
                    document_types=["annual_report"], section_types=_FINANCIAL_SECTIONS,
                )
                if not chunks:
                    chunks = retriever.search(
                        query=f"{query} {year}", top_k=12, years=[year],
                        document_types=["annual_report"],
                    )
                chunks = sorted(chunks, key=lambda c: _candidate_priority(metric, c))
                seen_pages = set()
                found = False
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
                    data = _vision_extract(
                        image_b64, metric, year, page, description,
                        chunk.get("content_text", ""),
                    )
                    elapsed = time.perf_counter() - started
                    if not data or data.get("metric") != metric or data.get("year") != year:
                        continue
                    try:
                        value = float(data.get("value_mad"))
                    except (TypeError, ValueError):
                        continue
                    low, high = VISION_BANDS[metric]
                    if not low <= abs(value) <= high:
                        continue
                    quote = _candidate_quote(metric, data, chunk.get("content_text", ""))
                    if not quote:
                        continue

                    accepted += 1
                    action = "validée"
                    if not options["dry_run"]:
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
                        total_written += 1
                        action = "écrite"
                    total_accepted += 1
                    self.stdout.write(self.style.SUCCESS(
                        f"{year}: {value:,.0f} MAD p.{page} ({action}, {elapsed:.1f}s)"
                    ))
                    found = True
                    break
                if not found:
                    self.stdout.write(self.style.WARNING(
                        f"{year}: aucune valeur {metric} vision validée"
                    ))
            self.stdout.write(
                f"{metric}: {accepted} validée(s), {written} écrite(s)"
                + (" (dry-run)" if options["dry_run"] else "")
            )

        self.stdout.write(self.style.SUCCESS(
            f"\nTotal: {total_accepted} valeur(s) vision validée(s), "
            f"{total_written} écrite(s)"
        ))
