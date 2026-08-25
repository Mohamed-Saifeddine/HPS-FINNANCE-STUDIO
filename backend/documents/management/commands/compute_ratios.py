"""Compute EBITDA, ROE, ROA, operating_margin deterministically from validated KPIs.

These are derived figures, not something worth asking an LLM to read off a
page: every absolute figure needed (net_income, equity, assets, ebit,
depreciation_amortization, revenue) is already extracted and validated in
FinancialMetric, so computing the ratio in code is strictly more reliable
than an LLM hunting for a number the report may not even state explicitly
(HPS only discloses EBITDA in prose, for some years) or state on a different
accounting scope. Consistent with the project rule: the LLM decides/extracts,
code calculates.

EBITDA = "Résultat d'exploitation" (ebit) + "Dotations d'exploitation"
(depreciation_amortization) — both real line items in the structured income
statement table, present most years, unlike the "EBITDA" label itself.

Written rows use extraction_method=computed and are always reliable=True — the
inputs already passed the extraction + cleaning gates, so the ratio inherits
their reliability rather than needing its own plausibility check.
"""

import statistics

from django.core.management.base import BaseCommand

from documents.models import FinancialMetric

Method = FinancialMetric.Method


class Command(BaseCommand):
    help = "Compute ROE/ROA/operating_margin from already-validated absolute KPIs (no LLM)."

    def add_arguments(self, parser):
        parser.add_argument("--clear", action="store_true",
                            help="Delete existing computed ratios before recomputing.")

    def handle(self, *args, **options):
        if options["clear"]:
            n = FinancialMetric.objects.filter(extraction_method=Method.COMPUTED).delete()[0]
            self.stdout.write(f"{n} ratio(s) calculé(s) supprimé(s).")

        years = sorted(set(
            FinancialMetric.objects.filter(reliable=True).values_list("year", flat=True)
        ))
        written = {"ebitda": 0, "roe": 0, "roa": 0, "operating_margin": 0,
                  "net_margin": 0, "ebitda_margin": 0, "net_debt": 0, "working_capital": 0}

        for year in years:
            net_income = self._pick(self._reliable("net_income", year))
            equity = self._pick(self._reliable("equity", year))
            assets = self._pick(self._reliable("assets", year))
            ebit = self._pick(self._reliable("ebit", year))
            revenue = self._pick(self._reliable("revenue", year))
            depreciation = self._pick(self._reliable("depreciation_amortization", year))
            liabilities = self._pick(self._reliable("liabilities", year))
            cash = self._pick(self._reliable("cash", year))
            current_assets = self._pick(self._reliable("current_assets", year))
            current_liabilities = self._pick(self._reliable("current_liabilities", year))

            ebitda_value = None
            if ebit and depreciation:
                ebitda_value = float(ebit.value) + float(depreciation.value)
                self._write("ebitda", year, ebitda_value, ebit.document, [ebit, depreciation])
                written["ebitda"] += 1
            if net_income and equity and float(equity.value) > 0:
                self._write("roe", year, float(net_income.value) / float(equity.value) * 100,
                            net_income.document, [net_income, equity])
                written["roe"] += 1
            if net_income and assets and float(assets.value) > 0:
                self._write("roa", year, float(net_income.value) / float(assets.value) * 100,
                            net_income.document, [net_income, assets])
                written["roa"] += 1
            if ebit and revenue and float(revenue.value) > 0:
                self._write("operating_margin", year, float(ebit.value) / float(revenue.value) * 100,
                            ebit.document, [ebit, revenue])
                written["operating_margin"] += 1
            if net_income and revenue and float(revenue.value) > 0:
                self._write("net_margin", year, float(net_income.value) / float(revenue.value) * 100,
                            net_income.document, [net_income, revenue])
                written["net_margin"] += 1
            if ebitda_value is not None and revenue and float(revenue.value) > 0:
                self._write("ebitda_margin", year, ebitda_value / float(revenue.value) * 100,
                            ebit.document, [ebit, depreciation, revenue])
                written["ebitda_margin"] += 1
            # Net debt = financial debt - cash on hand. `liabilities` here is
            # what backfill_metric.py extracts specifically as "dettes
            # financières" (not the total balance-sheet liabilities side),
            # so this is a true net financial debt, the figure EV needs —
            # not an approximation from the accounting total.
            if liabilities and cash:
                self._write("net_debt", year, float(liabilities.value) - float(cash.value),
                            liabilities.document, [liabilities, cash])
                written["net_debt"] += 1
            if current_assets and current_liabilities:
                self._write("working_capital", year,
                            float(current_assets.value) - float(current_liabilities.value),
                            current_assets.document, [current_assets, current_liabilities])
                written["working_capital"] += 1

        self.stdout.write(self.style.HTTP_INFO(f"\n{len(years)} année(s) examinée(s) :"))
        for metric, n in written.items():
            self.stdout.write(self.style.SUCCESS(f"  {metric:18s} {n} année(s) calculée(s)"))
        if written["operating_margin"] == 0:
            self.stdout.write(self.style.WARNING(
                "  (operating_margin nécessite 'ebit', qui n'est actuellement jamais "
                "extrait — voir kpi_extraction.py)"
            ))

    def _reliable(self, metric_name, year):
        """Reliable rows for (metric, year), preferring consolidated scope.

        Restricted to llm/computed extraction_method: 'regex' (v1) rows are never
        touched by clean_kpis, so they carry reliable=True by mere default, not by
        actual validation — including them here produced nonsense ratios (e.g. a
        2.6-trillion-MAD 'assets' regex row gave a 785% ROA on the first run).
        """
        qs = FinancialMetric.objects.filter(
            metric_name=metric_name, year=year, reliable=True,
            extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
        )
        consolidated = qs.filter(scope=FinancialMetric.Scope.CONSOLIDATED)
        return list(consolidated) if consolidated.exists() else list(qs)

    def _pick(self, rows):
        """Same dedup rule as kpi_tool: candidate closest to the median wins."""
        if not rows:
            return None
        if len(rows) == 1:
            return rows[0]
        median_value = statistics.median(float(r.value) for r in rows)
        return min(rows, key=lambda r: abs(float(r.value) - median_value))

    def _write(self, metric, year, value, document, sources):
        # EBITDA/net_debt/working_capital are MAD amounts; the rest are percentages.
        amount_metrics = {"ebitda", "net_debt", "working_capital"}
        unit = "MAD" if metric in amount_metrics else "%"
        sep = " - " if metric in ("net_debt", "working_capital") else (
            " + " if metric == "ebitda" else " ÷ ")
        note = sep.join(f"{s.metric_name}={float(s.value):,.0f}" for s in sources)
        # A computed ratio is not printed as a standalone line in the report,
        # but it must still point to the page containing the validated inputs.
        # Without this inheritance, ROE/ROA/margin answers had no clickable
        # source preview even though their underlying figures were cited.
        source_page = next((s.page_reference for s in sources if s.page_reference), None)
        source_quotes = [s.source_text for s in sources if s.source_text]
        FinancialMetric.objects.update_or_create(
            document=document, metric_name=metric, year=year,
            defaults={
                "value": round(value, 2),
                "unit": unit,
                "scope": FinancialMetric.Scope.CONSOLIDATED,
                "extraction_method": Method.COMPUTED,
                "reliable": True,
                "page_reference": source_page,
                "source_text": f"calculé : {note}; sources d'entrée : {' | '.join(source_quotes)}",
            },
        )
