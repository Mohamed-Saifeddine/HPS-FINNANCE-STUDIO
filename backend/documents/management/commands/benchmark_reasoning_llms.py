"""Compare GPT-compatible and Ollama reasoning on real HPS multi-hop questions."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from documents.services.agent.state_graph_workflow import (
    run_stategraph_multihop_workflow,
)


QUESTIONS = [
    (
        "acquisitions_revenue",
        "Analyse comment la croissance externe et les acquisitions ont influencé "
        "le chiffre d'affaires de HPS entre 2021 et 2025, puis expose les risques "
        "d'intégration.",
    ),
    (
        "international_revenue",
        "Explique comment l'expansion internationale a soutenu le chiffre d'affaires "
        "de HPS entre 2021 et 2025 et distingue les faits des déductions.",
    ),
    (
        "innovation_margin",
        "Analyse les liens documentés entre PowerCARD, la R&D et la marge "
        "opérationnelle de HPS entre 2021 et 2025, puis signale les informations "
        "manquantes.",
    ),
    (
        "cyber_continuity",
        "Quels liens les rapports établissent-ils entre les risques cyber, la "
        "continuité d'activité et la confiance des clients entre 2022 et 2025 ?",
    ),
    (
        "market_revenue",
        "Mets en relation l'évolution du chiffre d'affaires entre 2021 et 2025 "
        "avec la valorisation boursière actuelle, sans présenter la corrélation "
        "comme une causalité.",
    ),
]


def _metrics(provider, case_id, question, result):
    answer = result.get("answer", "") if result else ""
    workflow = result.get("workflow", {}) if result else {}
    calls = workflow.get("llm_calls", [])
    return {
        "provider": provider,
        "case": case_id,
        "question": question,
        "success": bool(result),
        "answer": answer,
        "answer_characters": len(answer),
        "citation_count": len(re.findall(r"\[[^\]]+,\s*p\.?\s*\d+", answer)),
        "source_count": len(result.get("sources", [])) if result else 0,
        "plan_steps": len(workflow.get("plan", {}).get("steps", [])),
        "coverage": workflow.get("evidence_pack", {}).get("coverage"),
        "total_seconds": workflow.get("timings", {}).get("total"),
        "planning_seconds": workflow.get("timings", {}).get("planning"),
        "retrieval_seconds": workflow.get("timings", {}).get("parallel_execution"),
        "synthesis_seconds": workflow.get("timings", {}).get("synthesis"),
        "input_tokens": sum(call.get("input_tokens") or 0 for call in calls),
        "output_tokens": sum(call.get("output_tokens") or 0 for call in calls),
        "total_tokens": sum(call.get("total_tokens") or 0 for call in calls),
        "llm_calls": calls,
        "plan": workflow.get("plan"),
        "missing_information": workflow.get("evidence_pack", {}).get("missing_information", []),
        "conflicts": workflow.get("evidence_pack", {}).get("conflicts", []),
        "has_literal_source_placeholder": "[Source]" in answer,
    }


class Command(BaseCommand):
    help = "Benchmark GPT-4o-mini vs Qwen on real StateGraph multi-hop questions."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=len(QUESTIONS))
        parser.add_argument(
            "--providers", nargs="+", default=["openai", "ollama"],
            choices=["openai", "ollama", "hybrid"],
        )
        parser.add_argument("--output", type=str)

    def handle(self, *args, **options):
        rows = []
        selected = QUESTIONS[:max(1, options["limit"])]
        previous = {
            name: os.environ.get(name)
            for name in (
                "REASONING_LLM_PROVIDER",
                "PLANNER_LLM_PROVIDER",
                "SYNTHESIS_LLM_PROVIDER",
            )
        }
        try:
            for provider in options["providers"]:
                model_provider = "openai" if provider == "hybrid" else provider
                os.environ["REASONING_LLM_PROVIDER"] = model_provider
                os.environ["PLANNER_LLM_PROVIDER"] = (
                    "ollama" if provider == "hybrid" else provider
                )
                os.environ["SYNTHESIS_LLM_PROVIDER"] = model_provider
                for case_id, question in selected:
                    self.stdout.write(f"[{provider}] {case_id} ...")
                    try:
                        result = run_stategraph_multihop_workflow(question)
                        row = _metrics(provider, case_id, question, result)
                    except Exception as exc:
                        row = _metrics(provider, case_id, question, None)
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    rows.append(row)
                    self.stdout.write(
                        f"  total={row.get('total_seconds')}s, "
                        f"output={row.get('output_tokens')} tokens, "
                        f"sources={row.get('source_count')}"
                    )
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        output = options["output"]
        if output:
            path = Path(output)
        else:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = Path(settings.BASE_DIR).parent / "tmp" / f"llm-benchmark-{stamp}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        self.stdout.write(self.style.SUCCESS(f"Benchmark écrit dans {path}"))
