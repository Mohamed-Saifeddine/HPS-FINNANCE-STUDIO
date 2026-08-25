import os
import re
import uuid

import requests
from django.core.management.base import BaseCommand
from django.utils import timezone
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector

from documents.models import Document, FinancialMetric
from documents.services.ollama_config import get_ollama_base_url

OLLAMA_URL = f"{get_ollama_base_url()}/api/embed"
DENSE_MODEL = "bge-m3"

# Rows reporting a per-share/per-unit figure, or a prior-year figure quoted
# inside a profit-appropriation table, must never be matched as this year's
# absolute total (e.g. "Résultat net PAR ACTION" or "... de l'exercice N-1").
EXCLUDED_LABEL_PATTERN = re.compile(
    r"par action|per share|par part|n-1|n - 1|exercice pr[ée]c[ée]dent|affectation",
    re.IGNORECASE,
)

# (metric, regex on the table row label) — order matters: EBITDA must be
# checked before EBIT, otherwise "EBIT" would match inside "EBITDA" rows too.
# Note: French balance sheets use "Total du Passif" for the liabilities+equity
# side, which by definition equals "Total de l'Actif" — it is NOT the English
# "Liabilities" (debts only), so we deliberately do not treat it as such here
# and instead look for an explicit "dettes"/"debt" total line.
METRIC_PATTERNS = [
    (FinancialMetric.MetricName.EBITDA, re.compile(r"ebitda", re.IGNORECASE)),
    (FinancialMetric.MetricName.EBIT, re.compile(r"\bebit\b", re.IGNORECASE)),
    (FinancialMetric.MetricName.REVENUE, re.compile(r"chiffre d.affaires|revenue", re.IGNORECASE)),
    (FinancialMetric.MetricName.NET_INCOME, re.compile(r"r[ée]sultat net|net income|net profit", re.IGNORECASE)),
    (FinancialMetric.MetricName.ASSETS, re.compile(r"total.*actif|total assets", re.IGNORECASE)),
    (FinancialMetric.MetricName.LIABILITIES, re.compile(r"total.*dettes|total debt", re.IGNORECASE)),
    (FinancialMetric.MetricName.EQUITY, re.compile(r"capitaux propres|equity", re.IGNORECASE)),
    (FinancialMetric.MetricName.CASH_FLOW, re.compile(r"flux de tr[ée]sorerie|cash flow", re.IGNORECASE)),
]

NUMBER_PATTERN = re.compile(r"\(?-?[\d\s .,]+\)?")


class Command(BaseCommand):
    help = "Parse pending documents with Docling, index chunks in Qdrant, extract KPI into FinancialMetric."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=None, help="Process at most N pending documents.")
        parser.add_argument("--document-id", type=int, default=None, help="Process a single document by id.")
        parser.add_argument("--no-ocr", action="store_true",
                            help="Disable OCR (fallback for PDFs whose OCR engine crashes natively).")

    def handle(self, *args, **options):
        self.qdrant = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"))
        self.collection = os.environ.get("QDRANT_COLLECTION", "report_chunks")
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        pipeline_options = PdfPipelineOptions()
        pipeline_options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.MPS)
        if options["no_ocr"]:
            pipeline_options.do_ocr = False
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
        )
        self.chunker = HybridChunker()

        queryset = Document.objects.filter(status=Document.Status.PENDING).order_by("year")
        if options["document_id"]:
            queryset = Document.objects.filter(pk=options["document_id"])
        if options["limit"]:
            queryset = queryset[: options["limit"]]

        total = queryset.count()
        self.stdout.write(f"{total} document(s) to ingest.")

        for index, document in enumerate(queryset, start=1):
            self.stdout.write(f"[{index}/{total}] {document.title} ({document.year}, {document.language})")
            try:
                self._ingest_one(document)
                document.status = Document.Status.INGESTED
                document.ingested_at = timezone.now()
                document.save(update_fields=["status", "ingested_at"])
                self.stdout.write(self.style.SUCCESS(f"  done."))
            except Exception as exc:
                document.status = Document.Status.FAILED
                document.save(update_fields=["status"])
                self.stderr.write(self.style.ERROR(f"  failed: {exc}"))

    def _ingest_one(self, document):
        result = self.converter.convert(document.file_path)
        doc = result.document

        chunks = list(self.chunker.chunk(doc))
        self.stdout.write(f"  {len(chunks)} chunk(s), {len(doc.tables)} table(s).")

        points = []
        for chunk_index, chunk in enumerate(chunks):
            text = self.chunker.contextualize(chunk)
            dense_vector = self._embed_dense(text)
            sparse_vector = next(self.sparse_model.embed([text]))

            page_number = self._first_page_number(chunk)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"document-{document.id}-chunk-{chunk_index}"))

            points.append(PointStruct(
                id=point_id,
                vector={
                    "dense": dense_vector,
                    "sparse": SparseVector(
                        indices=sparse_vector.indices.tolist(),
                        values=sparse_vector.values.tolist(),
                    ),
                },
                payload={
                    "document_id": document.id,
                    "year": document.year,
                    "document_type": document.document_type,
                    "language": document.language,
                    "page_number": page_number,
                    "content_text": text,
                },
            ))

        if points:
            self.qdrant.upsert(collection_name=self.collection, points=points)

        self._extract_metrics(document, doc)

    def _embed_dense(self, text):
        response = requests.post(OLLAMA_URL, json={"model": DENSE_MODEL, "input": text}, timeout=60)
        response.raise_for_status()
        return response.json()["embeddings"][0]

    def _first_page_number(self, chunk):
        try:
            return chunk.meta.doc_items[0].prov[0].page_no
        except (AttributeError, IndexError):
            return None

    def _extract_metrics(self, document, doc):
        # Clear any metrics from a previous ingestion run before re-extracting,
        # so a fix to the classification logic can't leave stale rows behind.
        FinancialMetric.objects.filter(document=document).delete()

        found = 0
        for table in doc.tables:
            try:
                df = table.export_to_dataframe(doc)
            except Exception:
                continue

            page_number = None
            try:
                page_number = table.prov[0].page_no
            except (AttributeError, IndexError):
                pass

            for _, row in df.iterrows():
                label = str(row.iloc[0])
                metric_name = self._classify_metric(label)
                if metric_name is None:
                    continue

                value = self._first_number_in_row(row)
                if value is None:
                    continue

                FinancialMetric.objects.update_or_create(
                    document=document,
                    metric_name=metric_name,
                    year=document.year,
                    defaults={
                        "value": value,
                        "unit": "unknown",
                        "page_reference": page_number,
                        "source_text": " | ".join(str(c) for c in row),
                    },
                )
                found += 1

        self.stdout.write(f"  {found} financial metric(s) extracted.")

    def _classify_metric(self, label):
        if EXCLUDED_LABEL_PATTERN.search(label):
            return None
        for metric_name, pattern in METRIC_PATTERNS:
            if pattern.search(label):
                return metric_name
        return None

    def _first_number_in_row(self, row):
        for cell in list(row)[1:]:
            text = str(cell).replace(" ", " ").strip()
            match = NUMBER_PATTERN.search(text)
            if not match:
                continue
            raw = match.group().strip()
            negative = raw.startswith("(") and raw.endswith(")")
            digits = re.sub(r"[^\d.,]", "", raw).replace(",", "")
            if not digits:
                continue
            # Guard against two adjacent columns being merged into one giant
            # number (e.g. "2 135 253 726  2 217 112 839" -> 20+ digits), which
            # is both nonsensical and overflows DecimalField(max_digits=20).
            if len(digits.split(".")[0]) > 15:
                continue
            try:
                value = float(digits)
            except ValueError:
                continue
            return -value if negative else value
        return None
