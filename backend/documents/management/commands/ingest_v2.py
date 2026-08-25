"""Ingestion v2 — table-aware chunking with enriched metadata.

Root-cause fix over v1: financial tables were flattened into unreadable text
("RESULTATNETPARTDUGROUP, 2024 = 75299358"), which broke both retrieval and
extraction. v2 walks the document structure and keeps each table as a STRUCTURED
markdown block, and tags every chunk with metadata that makes targeted retrieval
possible: is_table, section_type (income_statement / balance_sheet / key_figures /
narrative), and scope (consolidated / parent / unknown) — the latter resolves the
"837M parent vs 1267M consolidated" ambiguity.

Writes to a NEW collection (report_chunks_v2) so v1 stays intact as a fallback.
Idempotent: a document already present in v2 is skipped unless --force.
"""

import re
import uuid

import requests
from django.core.management.base import BaseCommand
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import TableItem
from docling_core.types.doc.labels import DocItemLabel
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, MatchValue, PointStruct,
    SparseVector, SparseVectorParams, VectorParams,
)

from documents.models import Document
from documents.services.ollama_config import get_ollama_base_url

OLLAMA_URL = f"{get_ollama_base_url()}/api/embed"
DENSE_MODEL = "bge-m3"
COLLECTION = "report_chunks_v2"
MAX_NARRATIVE_CHARS = 1600  # flush a narrative buffer past this size

# Section-type detection from the nearest heading text.
_SECTION_PATTERNS = [
    ("income_statement", re.compile(r"compte de (produits|r[ée]sultat)|produits et charges|income statement|profit.{0,3}loss", re.I)),
    ("balance_sheet", re.compile(r"\bbilan\b|balance sheet|actif|passif", re.I)),
    ("cash_flow", re.compile(r"flux de tr[ée]sorerie|cash flow|tableau de financement", re.I)),
    ("key_figures", re.compile(r"chiffres cl[ée]s|key figures|faits marquants|highlights|indicateurs", re.I)),
]
_CONSOLIDATED = re.compile(r"consolid[ée]|consolidated", re.I)
_PARENT = re.compile(r"comptes sociaux|soci[ée]t[ée] m[èe]re|comptes individuels|comptes annuels de la soci[ée]t[ée]", re.I)


class Command(BaseCommand):
    help = "Ingest documents with table-aware chunking and enriched metadata (v2)."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--document-id", type=int, default=None)
        parser.add_argument("--no-ocr", action="store_true")
        parser.add_argument("--force", action="store_true", help="Re-ingest even if already in v2.")
        parser.add_argument("--max-new", type=int, default=None,
                            help="Stop after ingesting N not-yet-done documents (memory-safe batching).")

    def handle(self, *args, **options):
        self.qdrant = QdrantClient(url="http://localhost:6333")
        self._ensure_collection()
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

        pipe = PdfPipelineOptions()
        pipe.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.MPS)
        if options["no_ocr"]:
            pipe.do_ocr = False
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipe)}
        )

        qs = Document.objects.all().order_by("year")
        if options["document_id"]:
            qs = qs.filter(pk=options["document_id"])
        if options["limit"]:
            qs = qs[: options["limit"]]

        total = qs.count()
        self.stdout.write(f"{total} document(s) candidate(s).")
        processed = 0
        for i, doc in enumerate(qs, 1):
            if not options["force"] and self._already_ingested(doc.id):
                continue
            self.stdout.write(f"[{i}/{total}] {doc.title} ({doc.year}, {doc.language})")
            try:
                n_chunks, n_tables = self._ingest_one(doc)
                self.stdout.write(self.style.SUCCESS(f"    ✓ {n_chunks} chunks ({n_tables} tableaux structurés)"))
            except Exception as exc:
                self.stderr.write(self.style.ERROR(f"    ✗ échec: {exc}"))
            processed += 1
            if options["max_new"] and processed >= options["max_new"]:
                self.stdout.write(f"(lot de {processed} atteint — arrêt propre)")
                break

    def _ensure_collection(self):
        if self.qdrant.collection_exists(COLLECTION):
            return
        self.qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
        self.stdout.write(self.style.WARNING(f"Collection '{COLLECTION}' créée."))

    def _already_ingested(self, document_id):
        count = self.qdrant.count(
            collection_name=COLLECTION,
            count_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]),
        ).count
        return count > 0

    def _ingest_one(self, document):
        result = self.converter.convert(document.file_path)
        doc = result.document
        chunks = self._table_aware_chunks(doc)

        points = []
        for idx, ch in enumerate(chunks):
            dense = self._embed_dense(ch["text"])
            sparse = next(self.sparse_model.embed([ch["text"]]))
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"v2-doc-{document.id}-chunk-{idx}"))
            points.append(PointStruct(
                id=point_id,
                vector={"dense": dense, "sparse": SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist())},
                payload={
                    "document_id": document.id,
                    "year": document.year,
                    "document_type": document.document_type,
                    "language": document.language,
                    "page_number": ch["page"],
                    "section": ch["section"],
                    "section_type": ch["section_type"],
                    "is_table": ch["is_table"],
                    "scope": ch["scope"],
                    "content_text": ch["text"],
                },
            ))
        # Upsert in batches to keep memory bounded on large reports.
        for start in range(0, len(points), 64):
            self.qdrant.upsert(collection_name=COLLECTION, points=points[start:start + 64])

        n_tables = sum(1 for c in chunks if c["is_table"])
        return len(chunks), n_tables

    def _table_aware_chunks(self, doc):
        chunks = []
        current_section = ""
        buf, buf_page = [], None

        def flush():
            nonlocal buf, buf_page
            text = "\n".join(t for t in buf if t).strip()
            if text:
                chunks.append(self._make_chunk(text, False, current_section, buf_page))
            buf, buf_page = [], None

        for item, _level in doc.iterate_items():
            page = None
            prov = getattr(item, "prov", None)
            if prov:
                page = prov[0].page_no

            if isinstance(item, TableItem):
                flush()
                try:
                    md = item.export_to_markdown(doc)
                except Exception:
                    md = ""
                if md.strip():
                    chunks.append(self._make_chunk(md, True, current_section, page))
                continue

            label = getattr(item, "label", None)
            text = getattr(item, "text", "") or ""
            if label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
                flush()
                current_section = text.strip()
            elif text:
                buf.append(text)
                buf_page = buf_page or page
                if sum(len(t) for t in buf) > MAX_NARRATIVE_CHARS:
                    flush()
        flush()
        return chunks

    def _make_chunk(self, text, is_table, section, page):
        return {
            "text": text,
            "is_table": is_table,
            "section": section,
            "section_type": self._section_type(section, text),
            "scope": self._scope(section, text),
            "page": page,
        }

    def _section_type(self, section, text):
        hay = f"{section}\n{text[:400]}"
        for name, pat in _SECTION_PATTERNS:
            if pat.search(hay):
                return name
        return "narrative"

    def _scope(self, section, text):
        # Scan the full chunk (tables can be long, the keyword may be anywhere).
        hay = f"{section}\n{text}"
        if _PARENT.search(hay):
            return "parent"
        if _CONSOLIDATED.search(hay):
            return "consolidated"
        return "unknown"

    def _embed_dense(self, text):
        resp = requests.post(OLLAMA_URL, json={"model": DENSE_MODEL, "input": text}, timeout=60)
        resp.raise_for_status()
        return resp.json()["embeddings"][0]
