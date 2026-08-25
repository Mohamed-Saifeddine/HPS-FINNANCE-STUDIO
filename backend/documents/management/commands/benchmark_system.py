"""Run a reproducible end-to-end benchmark across the production API routing."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from django.test import Client


CASES = [
    ("revenue_2024", "Quel était le chiffre d'affaires de HPS en 2024 ?", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("net_income_2024", "Quel était le résultat net de HPS en 2024 ?", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("ebitda_2023", "Donne l'EBITDA de HPS en 2023 avec sa source.", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("roe_2024", "Quel était le ROE de HPS en 2024 ?", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("roa_2024", "Quel était le ROA de HPS en 2024 ?", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("net_margin_2024", "Quelle était la marge nette de HPS en 2024 ?", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("revenue_comparison", "Compare le chiffre d'affaires entre 2021 et 2025 avec variation et CAGR.", "financial_comparison", "financial_workflow", {"compare_metric_tool"}),
    ("market_snapshot", "Donne le cours, la capitalisation, le PER et la date de récupération.", "market_analysis", "market_data", {"market_data_tool"}),
    ("altman", "Le score Altman Z est-il disponible ? Explique les composants manquants.", "valuation_analysis", "valuation_workflow", {"valuation_tool"}),
    ("revenue_chart", "Fais une courbe bleue du chiffre d'affaires entre 2021 et 2025.", "chart_generation", "chart_workflow", {"chart_tool"}),
    ("revenue_typo", "donne moi le chifre dafaire en 2024", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("margin_typo", "donne moi la marge nete en 2024", "kpi_lookup", "financial_workflow", {"financial_series_tool"}),
    ("profitability_ambiguous", "analyse la rentablité en 2024", "clarification_required", "clarification", set()),
    ("margin_ambiguous", "Analyse la marge de HPS en 2024.", "clarification_required", "clarification", set()),
    ("cash_ambiguous", "Analyse le cash de HPS en 2024.", "clarification_required", "clarification", set()),
    ("powercard_africa", "Que disent les rapports sur la stratégie PowerCARD en Afrique ?", "document_analysis", "document_agent", {"document_context_tool"}),
    ("rse", "Que disent les rapports sur la stratégie RSE de HPS en 2024 ?", "document_analysis", "document_agent", {"document_context_tool"}),
    ("cyber_risks", "Quels risques de cybersécurité sont mentionnés entre 2023 et 2025 ?", "document_analysis", "document_agent", {"document_context_tool"}),
    ("governance", "Quels engagements de gouvernance sont présentés dans le rapport 2023 ?", "document_analysis", "document_agent", {"document_context_tool"}),
    ("report_comparison", "Pour les données du rapport 2025 relatives à 2024, détecte les écarts avec le rapport 2024.", "financial_comparison", "financial_workflow", {"report_comparison_tool"}),
    ("acquisition_revenue", "Analyse comment les acquisitions ont influencé le chiffre d'affaires entre 2021 et 2025 et expose les risques d'intégration.", "multi_hop_analysis", "stategraph_multi_hop", {"financial_series_tool", "retriever_tool"}),
    ("international_revenue", "Explique comment l'expansion internationale a soutenu le chiffre d'affaires entre 2021 et 2025 et distingue les faits des déductions.", "multi_hop_analysis", "stategraph_multi_hop", {"financial_series_tool", "retriever_tool"}),
    ("innovation_margin", "Analyse les liens documentés entre PowerCARD, la R&D et la marge opérationnelle entre 2021 et 2025.", "multi_hop_analysis", "stategraph_multi_hop", {"financial_series_tool", "retriever_tool"}),
    ("cyber_continuity", "Quels liens les rapports établissent-ils entre cybersécurité, continuité de service et confiance client entre 2022 et 2025 ?", "multi_hop_analysis", "stategraph_multi_hop", {"retriever_tool"}),
    ("market_revenue", "Mets en relation l'évolution du chiffre d'affaires entre 2021 et 2025 avec la valorisation boursière actuelle, sans présenter la corrélation comme une causalité.", "multi_hop_analysis", "stategraph_multi_hop", {"financial_series_tool", "market_data_tool"}),
    ("external_growth_debt", "Comment la croissance externe influence-t-elle la dette nette et la rentabilité de HPS entre 2021 et 2025 ?", "multi_hop_analysis", "stategraph_multi_hop", {"financial_series_tool", "retriever_tool"}),
    ("saas_ebitda", "Analyse comment le SaaS et les revenus récurrents influencent la marge EBITDA entre 2021 et 2025.", "multi_hop_analysis", "stategraph_multi_hop", {"financial_series_tool", "retriever_tool"}),
    ("powercard_growth", "Comment PowerCARD contribue-t-il à la croissance et quels risques sont cités ?", "document_analysis", "document_agent", {"document_context_tool"}),
    ("roe_chart", "Fais des barres violettes du ROE pour les trois dernières années.", "chart_generation", "chart_workflow", {"chart_tool"}),
    ("complete_analysis", "Analyse le chiffre d'affaires, le résultat net et la marge nette entre 2021 et 2025, puis conclus.", "financial_comparison", "financial_workflow", {"financial_series_tool"}),
]


class Command(BaseCommand):
    help = "Benchmark 30 production questions with routing, tool and latency checks."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=len(CASES))
        parser.add_argument("--output", type=str)

    def handle(self, *args, **options):
        client = Client()
        rows = []
        for case_id, question, expected_intent, expected_workflow, expected_tools in CASES[: options["limit"]]:
            started = time.perf_counter()
            response = client.post(
                "/api/ask",
                data=json.dumps({"question": question, "agent": "multi"}),
                content_type="application/json",
                HTTP_HOST="127.0.0.1",
            )
            wall_seconds = round(time.perf_counter() - started, 3)
            try:
                payload = response.json()
            except ValueError:
                payload = {"error": response.content.decode("utf-8", errors="replace")[:500]}
            intelligence = payload.get("query_intelligence") or {}
            tools = {item.get("name") for item in payload.get("tools", []) if isinstance(item, dict)}
            answer = payload.get("answer") or ""
            checks = {
                "http_ok": response.status_code == 200,
                "answer_present": len(answer.strip()) >= 20,
                "intent_ok": intelligence.get("intent") == expected_intent,
                "workflow_ok": intelligence.get("recommended_workflow") == expected_workflow,
                "tools_ok": expected_tools.issubset(tools),
                "no_source_placeholder": "[Source]" not in answer,
            }
            row = {
                "case": case_id,
                "question": question,
                "status": response.status_code,
                "success": all(checks.values()),
                "checks": checks,
                "intent": intelligence.get("intent"),
                "workflow": intelligence.get("recommended_workflow"),
                "tools": sorted(tools),
                "wall_seconds": wall_seconds,
                "reported_seconds": payload.get("elapsed"),
                "answer_characters": len(answer),
                "source_count": len(payload.get("sources", [])),
                "answer": answer,
            }
            rows.append(row)
            mark = "OK" if row["success"] else "FAIL"
            self.stdout.write(f"[{mark}] {case_id}: {wall_seconds:.2f}s {sorted(tools)}")

        output = options["output"]
        path = Path(output) if output else Path(settings.BASE_DIR).parent / "tmp" / "system-benchmark-30.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        times = [row["wall_seconds"] for row in rows]
        passed = sum(row["success"] for row in rows)
        self.stdout.write(self.style.SUCCESS(
            f"{passed}/{len(rows)} contrôles réussis | moyenne={statistics.mean(times):.2f}s "
            f"médiane={statistics.median(times):.2f}s total={sum(times):.2f}s | {path}"
        ))
