from django.core.management.base import BaseCommand

from documents.models import Document, FinancialMetric
from documents.services.agent.kpi_extraction import CANONICAL_METRICS, build_chain, is_valid_kpi
from documents.services.retrieval import HybridRetriever

TARGET_SECTIONS = ["income_statement", "balance_sheet", "cash_flow", "key_figures"]


class Command(BaseCommand):
    help = "Extract clean, validated KPIs from annual reports (Pydantic + LCEL) into FinancialMetric."

    def add_arguments(self, parser):
        parser.add_argument("--document-id", type=int, default=None)
        parser.add_argument("--clear-llm", action="store_true",
                            help="Delete existing LLM-extracted metrics before re-extracting.")
        parser.add_argument("--skip-done", action="store_true",
                            help="Skip reports that already have LLM-extracted metrics (resume).")

    def handle(self, *args, **options):
        self.retriever = HybridRetriever()
        self.chain = build_chain()

        qs = Document.objects.filter(document_type="annual_report").order_by("year")
        if options["document_id"]:
            qs = qs.filter(pk=options["document_id"])

        total = qs.count()
        self.stdout.write(f"{total} rapport(s) annuel(s) à traiter.\n")
        for i, doc in enumerate(qs, 1):
            if options["skip_done"] and FinancialMetric.objects.filter(
                document=doc, extraction_method=FinancialMetric.Method.LLM
            ).exists():
                continue
            self.stdout.write(f"[{i}/{total}] {doc.title} ({doc.year}, {doc.language})")
            if options["clear_llm"]:
                FinancialMetric.objects.filter(
                    document=doc, extraction_method=FinancialMetric.Method.LLM
                ).delete()
            kept = self._extract_for(doc)
            self.stdout.write(self.style.SUCCESS(f"    ✓ {kept} KPI validé(s) écrit(s)"))

    def _extract_for(self, doc):
        chunks = self.retriever.search(
            query=(f"chiffre d'affaires résultat net résultat d'exploitation dotations "
                   f"amortissements total actif capitaux propres consolidés {doc.year}"),
            top_k=10, years=[doc.year], document_ids=[doc.id], section_types=TARGET_SECTIONS,
        )
        # EBITDA at HPS is reported in the management commentary / highlights, not in
        # the income statement itself, so it lives in section_type="narrative" and the
        # search above (restricted to TARGET_SECTIONS) never sees it — confirmed by
        # grepping the corpus: every "EBITDA ... MMAD" mention is tagged narrative.
        # A second, unrestricted, keyword-targeted search pulls those passages in too.
        ebitda_chunks = self.retriever.search(
            query="EBITDA marge EBITDA excédent brut d'exploitation",
            top_k=4, years=[doc.year], document_ids=[doc.id],
        )
        seen_ids = {c["id"] for c in chunks}
        chunks += [c for c in ebitda_chunks if c["id"] not in seen_ids]
        if not chunks:
            return 0
        context = "\n---\n".join(
            f"[p.{c['page_number']}] {c['content_text']}" for c in chunks
        )
        extraction = self.chain.invoke({
            "year": doc.year,
            "context": context[:8000],  # keep the prompt within a safe budget
            "metrics": ", ".join(CANONICAL_METRICS),
        })

        kept = 0
        seen = set()
        for kpi in extraction.kpis:
            if kpi.metric in seen or not is_valid_kpi(kpi):
                continue
            seen.add(kpi.metric)
            FinancialMetric.objects.update_or_create(
                document=doc, metric_name=kpi.metric, year=doc.year,
                defaults={
                    "value": kpi.value,
                    "unit": "MAD",
                    "scope": kpi.scope,
                    "extraction_method": FinancialMetric.Method.LLM,
                    "page_reference": kpi.page,
                    "source_text": kpi.quote,
                },
            )
            kept += 1
            self.stdout.write(f"      · {kpi.metric} = {kpi.value:,.0f} ({kpi.scope})")
        return kept
