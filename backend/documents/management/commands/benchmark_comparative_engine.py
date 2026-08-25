"""Benchmark the production Comparative Analysis Engine through /api/ask."""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from django.test import Client


CASES = [
    (
        "single_metric_fast_path",
        "Compare le chiffre d'affaires entre 2021 et 2025, calcule les variations annuelles, la variation totale et le CAGR.",
        {"financial_series_tool"},
    ),
    (
        "multi_metric_comparison",
        "Compare le chiffre d'affaires et le résultat net entre 2021 et 2025, puis conclus.",
        {"comparative_analysis_engine", "financial_commentary_engine"},
    ),
    (
        "explained_significant_variances",
        "Analyse le chiffre d'affaires et le résultat net de 2021 à 2025, identifie les tendances, les années hautes et basses, puis explique les écarts significatifs.",
        {"comparative_analysis_engine", "retriever_tool"},
    ),
    (
        "budget_actual_unavailable",
        "Compare le budget 2024 au chiffre d'affaires réalisé en 2024 et explique l'écart.",
        {"comparative_analysis_engine"},
    ),
    (
        "multi_series_chart",
        "Compare le chiffre d'affaires et le résultat net entre 2021 et 2025, puis crée un graphique en courbes bleu et violet.",
        {"comparative_analysis_engine", "chart_tool"},
    ),
    (
        "report_vintage",
        "Compare le chiffre d'affaires 2023 publié dans le rapport 2023 avec la valeur 2023 reprise dans le rapport 2024.",
        {"comparative_analysis_engine"},
    ),
    (
        "market_relation",
        "Mets en relation l'évolution du chiffre d'affaires entre 2021 et 2025 avec la capitalisation boursière actuelle, sans présenter la corrélation comme une causalité.",
        {"comparative_analysis_engine", "market_data_tool"},
    ),
]


class Command(BaseCommand):
    help = "Benchmark comparative analysis routing, latency, evidence and outputs."

    def add_arguments(self, parser):
        parser.add_argument("--output", type=str)
        parser.add_argument("--limit", type=int, default=len(CASES))

    def handle(self, *args, **options):
        client = Client(raise_request_exception=False)
        rows = []
        for case_id, question, expected_tools in CASES[: options["limit"]]:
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
            workflow = payload.get("workflow") or {}
            tools = [
                item.get("name") for item in payload.get("tools") or []
                if isinstance(item, dict)
            ]
            tool_set = set(tools)
            answer = payload.get("answer") or ""
            checks = {
                "http_ok": response.status_code == 200,
                "answer_present": len(answer.strip()) >= 20,
                "expected_tools_present": expected_tools.issubset(tool_set),
                "no_generic_default": "Je peux analyser HPS sur plusieurs axes" not in answer,
                "no_source_placeholder": "[Source]" not in answer,
            }
            llm_calls = workflow.get("llm_calls") or []
            row = {
                "case": case_id,
                "question": question,
                "success": all(checks.values()),
                "checks": checks,
                "http_status": response.status_code,
                "wall_seconds": wall_seconds,
                "reported_seconds": payload.get("elapsed"),
                "workflow_type": workflow.get("type"),
                "timings": workflow.get("timings") or {},
                "tools": tools,
                "source_count": len(payload.get("sources") or []),
                "chart_series_count": payload.get("chart_series_count", 0),
                "chart_series_labels": payload.get("chart_series_labels") or [],
                "commentary_mode": (workflow.get("commentary") or {}).get("mode"),
                "comparative_status": (workflow.get("comparative_analysis") or {}).get("status"),
                "targeted_search_count": (workflow.get("comparative_analysis") or {}).get("executed_search_count", 0),
                "llm_call_count": len(llm_calls),
                "input_tokens": sum(call.get("input_tokens") or 0 for call in llm_calls),
                "output_tokens": sum(call.get("output_tokens") or 0 for call in llm_calls),
                "total_tokens": sum(call.get("total_tokens") or 0 for call in llm_calls),
                "llm_calls": llm_calls,
                "answer": answer,
            }
            rows.append(row)
            mark = "OK" if row["success"] else "FAIL"
            self.stdout.write(
                f"[{mark}] {case_id}: {wall_seconds:.3f}s, "
                f"LLM={len(llm_calls)}, sources={row['source_count']}"
            )

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = (
            Path(options["output"])
            if options.get("output")
            else Path(settings.BASE_DIR).parent / "tmp" / f"comparative-engine-benchmark-{stamp}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "generated_at": datetime.now().isoformat(),
            "passed": sum(row["success"] for row in rows),
            "total": len(rows),
            "total_wall_seconds": round(sum(row["wall_seconds"] for row in rows), 3),
            "mean_wall_seconds": round(statistics.mean(row["wall_seconds"] for row in rows), 3),
            "median_wall_seconds": round(statistics.median(row["wall_seconds"] for row in rows), 3),
        }
        path.write_text(
            json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.stdout.write(self.style.SUCCESS(f"{summary} | {path}"))
