from django.core.management.base import BaseCommand

from documents.services.retrieval import HybridRetriever


class Command(BaseCommand):
    help = "Test the hybrid retrieval service from the command line."

    def add_arguments(self, parser):
        parser.add_argument("query", type=str, help="The natural-language question.")
        parser.add_argument("--top-k", type=int, default=5)
        parser.add_argument("--years", type=int, nargs="*", help="Restrict to these years, e.g. --years 2023 2024.")
        parser.add_argument("--types", type=str, nargs="*", help="Restrict to document types, e.g. --types annual_report.")
        parser.add_argument("--language", type=str, choices=["fr", "en"], default=None)

    def handle(self, *args, **options):
        retriever = HybridRetriever()
        results = retriever.search(
            query=options["query"],
            top_k=options["top_k"],
            years=options["years"],
            document_types=options["types"],
            language=options["language"],
        )

        self.stdout.write(self.style.SUCCESS(f'\nQuery: "{options["query"]}"  ({len(results)} results)\n'))
        for rank, r in enumerate(results, 1):
            header = f"[{rank}] score={r['score']:.4f} | {r['document_type']} {r['year']} ({r['language']}) p.{r['page_number']}"
            self.stdout.write(self.style.HTTP_INFO(header))
            snippet = " ".join(r["content_text"].split())[:220]
            self.stdout.write(f"    {snippet}\n")
