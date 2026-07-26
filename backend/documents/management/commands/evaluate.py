"""Evaluate the retriever (and optionally the agent) against the QA benchmark.

Retrieval precision@k: for a benchmark question, does the retriever surface the
right evidence — a chunk from the correct year AND a financial-statement section
(for quantitative) / the right report (for qualitative) — within the top-k?

`--retriever hybrid|advanced` selects the baseline hybrid search or the advanced
one (Query Fusion + MMR + Re-ranking). Run both to compare and prove the gain.
"""

from django.core.management.base import BaseCommand

from documents.models import QABenchmark
from documents.services.retrieval import HybridRetriever

FINANCIAL_SECTIONS = {"income_statement", "balance_sheet", "cash_flow", "key_figures"}


class Command(BaseCommand):
    help = "Measure retrieval precision@k of the retriever on the QA benchmark."

    def add_arguments(self, parser):
        parser.add_argument("--retriever", choices=["hybrid", "advanced"], default="hybrid")
        parser.add_argument("--k", type=int, default=5)
        parser.add_argument("--category", choices=["quantitative", "qualitative"], default=None)
        parser.add_argument("--targeted", action="store_true",
                            help="Route quantitative questions to financial sections "
                                 "(represents what the Financial Agent actually does).")
        parser.add_argument("--n-variants", type=int, default=3,
                            help="Query-fusion paraphrases (0 = no fusion, much faster).")
        parser.add_argument("--search-all", action="store_true",
                            help="Do NOT give the retriever the year: it must find the right "
                                 "year's report among ALL documents (harder, more realistic).")

    def handle(self, *args, **options):
        retriever = HybridRetriever()
        k = options["k"]
        use_advanced = options["retriever"] == "advanced"

        items = QABenchmark.objects.all()
        if options["category"]:
            items = items.filter(category=options["category"])

        buckets = {"quantitative": [], "qualitative": []}
        for item in items:
            hit_rank = self._eval_item(retriever, item, k, use_advanced, options["targeted"],
                                       options["n_variants"], options["search_all"])
            buckets[item.category].append(hit_rank)

        self.stdout.write(self.style.HTTP_INFO(
            f"\n=== Évaluation retriever '{options['retriever']}' (k={k}) ===\n"
        ))
        for cat, ranks in buckets.items():
            if not ranks:
                continue
            self._report(cat, ranks, k)

    def _eval_item(self, retriever, item, k, use_advanced, targeted, n_variants, search_all):
        """Return the 1-based rank of the first correct chunk, or None if miss."""
        # search_all: don't hand the retriever the year — it must find it among all docs.
        years = None if search_all else ([item.source_year] if item.source_year else None)
        # The Financial Agent routes quantitative questions to financial sections.
        sections = (list(FINANCIAL_SECTIONS)
                    if targeted and item.category == QABenchmark.Category.QUANTITATIVE else None)
        if use_advanced:
            hits = retriever.search_advanced(item.question, top_k=k, years=years,
                                             section_types=sections, n_variants=n_variants)
        else:
            hits = retriever.search(item.question, top_k=k, years=years, section_types=sections)

        for rank, h in enumerate(hits, 1):
            if self._is_correct(item, h):
                return rank
        return None

    def _is_correct(self, item, chunk):
        if chunk.get("year") != item.source_year:
            return False
        if item.category == QABenchmark.Category.QUANTITATIVE:
            # Non-circular when searching ALL documents: did the retriever surface the
            # RIGHT year's financial statement among the whole 20-year corpus?
            return chunk.get("section_type") in FINANCIAL_SECTIONS
        # Qualitative: reaching the right year's report is enough.
        return True

    def _report(self, category, ranks, k):
        n = len(ranks)
        p1 = sum(1 for r in ranks if r == 1) / n
        p3 = sum(1 for r in ranks if r and r <= 3) / n
        pk = sum(1 for r in ranks if r is not None) / n
        # Mean Reciprocal Rank: rewards ranking the right chunk higher.
        mrr = sum((1 / r) for r in ranks if r) / n
        self.stdout.write(f"{category.upper()}  ({n} questions)")
        self.stdout.write(f"  precision@1 : {p1:6.1%}")
        self.stdout.write(f"  precision@3 : {p3:6.1%}")
        self.stdout.write(f"  precision@{k} : {pk:6.1%}")
        self.stdout.write(f"  MRR         : {mrr:6.3f}\n")
