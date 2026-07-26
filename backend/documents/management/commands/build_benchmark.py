"""Build the evaluation benchmark.

Quantitative Q&A pairs are auto-generated from the validated LLM-extracted KPIs
(each metric is a question whose ground-truth value AND source we already know).
A handful of qualitative pairs are hand-authored. This benchmark is the objective
yardstick required by the subject (accuracy / faithfulness / retrieval precision).
"""

from django.core.management.base import BaseCommand

from documents.models import FinancialMetric, QABenchmark

METRIC_LABEL_FR = {
    "revenue": "chiffre d'affaires consolidé",
    "net_income": "résultat net consolidé",
    "ebitda": "EBITDA",
    "ebit": "résultat d'exploitation (EBIT)",
    "assets": "total des actifs",
    "liabilities": "total des dettes",
    "equity": "total des capitaux propres",
    "cash_flow": "flux de trésorerie",
}

# Hand-authored qualitative items (ground truth = which report/year discusses it).
QUALITATIVE = [
    ("Quelle est la stratégie RSE de HPS ?", "HPS intègre les enjeux ESG dans sa stratégie, avec un comité Stratégie & RSE.", 2024),
    ("Quels sont les principaux facteurs de risque identifiés par HPS ?", "Risques opérationnels, de marché, cyber et de change évoqués dans le rapport de gestion.", 2024),
    ("Quels sont les relais de croissance géographiques de HPS ?", "Les Amériques et l'Asie sont des relais de croissance majeurs.", 2024),
    ("Comment HPS aborde-t-il la cybersécurité ?", "Déploiement d'un SOC et renforcement de la sécurité des endpoints.", 2025),
    ("Quelle est la politique de dividende de HPS ?", "Distribution d'un dividende par action en hausse.", 2024),
    ("Quels engagements environnementaux HPS a-t-il pris ?", "Réduction de l'empreinte environnementale et démarche de durabilité.", 2023),
]


class Command(BaseCommand):
    help = "Generate the QA benchmark from validated KPIs (quantitative) + manual (qualitative)."

    def add_arguments(self, parser):
        parser.add_argument("--clear", action="store_true", help="Delete existing benchmark first.")
        parser.add_argument("--min-year", type=int, default=2015,
                            help="Only build quantitative items from this year on (older LLM "
                                 "extractions are unreliable; ground truth must be trustworthy).")

    def handle(self, *args, **options):
        if options["clear"]:
            QABenchmark.objects.all().delete()
            self.stdout.write("Benchmark existant supprimé.")

        n_quant = self._build_quantitative(options["min_year"])
        n_qual = self._build_qualitative()
        self.stdout.write(self.style.SUCCESS(
            f"\nBenchmark construit : {n_quant} quantitatif(s) + {n_qual} qualitatif(s)."
        ))

    def _build_quantitative(self, min_year):
        metrics = (
            FinancialMetric.objects
            .filter(extraction_method=FinancialMetric.Method.LLM, year__gte=min_year,
                    reliable=True)  # skip rows the cleaning pass flagged as untrustworthy
            .select_related("document")
            .order_by("year", "metric_name")
        )
        seen = set()
        count = 0
        for m in metrics:
            key = (m.metric_name, m.year)
            if key in seen or m.metric_name not in METRIC_LABEL_FR:
                continue
            # Prefer the annual report as the canonical source for this (metric, year).
            if m.document.document_type != "annual_report":
                if metrics.filter(metric_name=m.metric_name, year=m.year,
                                  document__document_type="annual_report").exists():
                    continue
            seen.add(key)
            label = METRIC_LABEL_FR[m.metric_name]
            QABenchmark.objects.update_or_create(
                question=f"Quel était le {label} de HPS en {m.year} ?",
                defaults={
                    "expected_answer": f"{float(m.value):,.0f} MAD".replace(",", " "),
                    "expected_value": m.value,
                    "category": QABenchmark.Category.QUANTITATIVE,
                    "source_document": m.document,
                    "source_year": m.year,
                    "metric_name": m.metric_name,
                },
            )
            count += 1
        return count

    def _build_qualitative(self):
        count = 0
        for question, answer, year in QUALITATIVE:
            QABenchmark.objects.update_or_create(
                question=question,
                defaults={
                    "expected_answer": answer,
                    "category": QABenchmark.Category.QUALITATIVE,
                    "source_year": year,
                },
            )
            count += 1
        return count
