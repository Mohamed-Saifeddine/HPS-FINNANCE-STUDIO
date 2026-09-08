"""Production LangGraph for evidence-first multi-hop analysis.

The graph reuses the planner and deterministic tools, executes independent
retrieval hops concurrently, builds one shared evidence pack, verifies it,
then produces one grounded financial commentary and an optional chart.
"""

import json
import operator
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, NotRequired, TypedDict

import requests
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from documents.services.agent import multi_hop_workflow as legacy
from documents.services.agent.comparative_analysis import (
    build_comparative_analysis,
    requested_comparison_type,
)
from documents.services.agent.evidence_builder import (
    build_evidence_pack,
    response_sources,
)
from documents.services.agent.evidence_verifier import (
    MAX_EVIDENCE_RETRIES,
    step_signature,
    verify_evidence,
)
from documents.services.agent.financial_commentary import (
    generate_financial_commentary,
)
from documents.services.agent.management_claim_verification import (
    generate_management_claim_verification,
    management_claim_intent,
    should_verify_management_claim,
)
from documents.services.agent.narrative_consistency import (
    generate_narrative_consistency,
    narrative_search_steps,
    should_compare_narratives,
)
from documents.services.agent.outlook_verification import (
    DEFAULT_OUTLOOK_METRICS,
    generate_outlook_verification,
    outlook_plan_steps,
    should_verify_outlook,
)
from documents.services.agent.executive_summary import (
    generate_executive_summary,
    should_generate_executive_summary,
)
from documents.services.agent.financial_report_generator import (
    prepare_financial_report,
    should_generate_financial_report,
)
from documents.services.agent.plan_repairer import repair_plan
from documents.services.agent.query_normalizer import normalize_query


class MultiHopGraphState(TypedDict):
    question: str
    plan: NotRequired[dict[str, Any]]
    step: NotRequired[dict[str, Any]]
    results: Annotated[list[dict[str, Any]], operator.add]
    evidence_pack: NotRequired[dict[str, Any]]
    evidence_verification: NotRequired[dict[str, Any]]
    commentary: NotRequired[dict[str, Any]]
    management_claim_verification: NotRequired[dict[str, Any]]
    narrative_consistency: NotRequired[dict[str, Any]]
    outlook_verification: NotRequired[dict[str, Any]]
    executive_summary: NotRequired[dict[str, Any]]
    financial_report: NotRequired[dict[str, Any]]
    comparative_analysis: NotRequired[dict[str, Any]]
    comparative_search_steps: NotRequired[list[dict[str, Any]]]
    comparative_search_done: NotRequired[bool]
    comparative_search_count: NotRequired[int]
    retry_steps: NotRequired[list[dict[str, Any]]]
    retry_count: NotRequired[int]
    attempted_retry_signatures: NotRequired[list[str]]
    answer: NotRequired[str]
    chart_result: NotRequired[dict[str, Any]]
    timings: NotRequired[dict[str, Any]]
    llm_calls: NotRequired[list[dict[str, Any]]]


SPECIALIZED_MAX_STEPS = 10


def _merge_plan_steps(existing, additions, *, max_steps=SPECIALIZED_MAX_STEPS):
    """Merge specialist retrieval without replacing mandatory KPI steps."""
    merged = []
    seen = set()
    used_ids = set()
    for index, original in enumerate(list(existing or []) + list(additions or []), start=1):
        step = dict(original)
        signature = (
            step.get("kind"), step.get("metric"),
            " ".join(str(step.get("query") or "").lower().split()),
            tuple(step.get("years") or []),
        )
        if signature in seen:
            continue
        seen.add(signature)
        step_id = step.get("id") or f"step_{index}"
        if step_id in used_ids:
            step_id = f"{step_id}_{index}"
        step["id"] = step_id
        used_ids.add(step_id)
        merged.append(step)
        if len(merged) >= max_steps:
            break
    return merged


def _has_financial_steps(state: MultiHopGraphState) -> bool:
    return any(
        step.get("kind") == "financial_series"
        for step in (state.get("plan") or {}).get("steps", [])
    )


def _plan_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    requirements = normalize_query(state["question"])
    explicit_comparison = requested_comparison_type(state["question"])
    narrative_consistency = should_compare_narratives(state["question"])
    outlook_verification = should_verify_outlook(state["question"])
    if outlook_verification and not requirements.get("metrics"):
        requirements["metrics"] = list(DEFAULT_OUTLOOK_METRICS)
        requirements["requires_financial_data"] = True
    if explicit_comparison:
        # Budget/Forecast values are not documentary narrative. Avoid asking
        # the planner to create broad report searches when no validated series
        # of that type exists in the current data contract.
        requirements["requires_documentary_data"] = False
    llm_calls = list(state.get("llm_calls", []))
    structured_only = explicit_comparison is not None or (
        requirements.get("requires_financial_data")
        and not requirements.get("requires_documentary_data")
        and (
            requirements.get("requires_market_data")
            or requirements.get("requires_valuation")
            or len(requirements.get("metrics", [])) > 1
            or len(requirements.get("years", [])) > 1
        )
    )
    if structured_only or narrative_consistency or outlook_verification:
        # The required steps are already explicit and validated: asking a model
        # to rediscover them added one network round trip and, during a proxy
        # slowdown, more than a minute. PlanRepairer builds the exact financial,
        # market and valuation steps from these deterministic requirements.
        raw_plan = {
            "objective": requirements["original_query"],
            "steps": [],
        }
    else:
        try:
            raw_plan = legacy.build_multihop_plan(
                state["question"], llm_trace=llm_calls
            )
        except (
            requests.RequestException,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ):
            raw_plan = None
    max_steps = (
        SPECIALIZED_MAX_STEPS
        if requirements.get("requires_report_generation")
        or narrative_consistency
        or outlook_verification
        else legacy.MAX_STEPS
    )
    plan = repair_plan(raw_plan, requirements, max_steps=max_steps)
    if narrative_consistency:
        plan = plan or {
            "objective": requirements["original_query"],
            "steps": [],
            "chart": requirements.get("chart"),
        }
        # Temporal narrative searches need balanced coverage. One parallel hop
        # per explicit publication year prevents a globally relevant report
        # from occupying every retrieval slot.
        narrative_limit = max_steps - 2 if outlook_verification else max_steps
        plan["steps"] = _merge_plan_steps(
            plan.get("steps"),
            narrative_search_steps(state["question"], max_steps=max_steps),
            max_steps=narrative_limit,
        )
    if outlook_verification:
        plan = plan or {
            "objective": requirements["original_query"],
            "steps": [],
            "chart": requirements.get("chart"),
        }
        outlook_steps = [
            step for step in outlook_plan_steps(
                state["question"], requirements.get("metrics"), max_steps=max_steps
            )
            if step.get("kind") == "document_search"
        ]
        plan["steps"] = _merge_plan_steps(
            plan.get("steps"), outlook_steps, max_steps=max_steps,
        )
    if explicit_comparison and not plan:
        plan = {
            "objective": requirements["original_query"],
            "steps": [],
            "chart": legacy.parse_chart_request(state["question"]),
        }
    if explicit_comparison and plan:
        # Budget/Forecast series are not part of the validated data contract.
        # Running financial/documentary hops here only collects unrelated
        # actual figures and source cards, while the final decision is already
        # known to be ``not_available``. Keep the request in the comparative
        # engine, but skip every evidence hop until such a series is imported.
        plan["steps"] = []
    if should_generate_financial_report(state["question"]) and plan:
        chart_details = plan.get("chart")
        if chart_details and not chart_details.get("chart_type"):
            # A validated report is a final deliverable: a generic request for
            # available charts should render directly instead of opening a
            # second chart-choice conversation.
            palette = ["violet", "bleu", "turquoise", "orange", "vert", "rouge"]
            metric_count = max(1, len(requirements.get("metrics") or []))
            plan["chart"] = {
                **chart_details,
                "chart_type": "line",
                "colors": palette[:metric_count],
                "color": palette[0],
            }
    return {
        "plan": plan or {},
        "timings": {"planning": round(time.perf_counter() - started, 3)},
        "llm_calls": llm_calls,
    }


def _dispatch_steps(state: MultiHopGraphState):
    steps = state.get("plan", {}).get("steps", [])
    if not steps:
        if requested_comparison_type(state["question"]):
            return "comparative_analysis"
        return END
    return [Send("execute_step", {"step": step, "results": []}) for step in steps]


def _execute_step_node(state: MultiHopGraphState) -> dict[str, Any]:
    step = state["step"]
    try:
        result = legacy._execute_step(step)
    except Exception as exc:
        result = {
            "step": step,
            "evidence": [f"Étape indisponible : {type(exc).__name__}"],
            "sources": [],
            "tool": {"name": step["kind"], "args": step},
            "elapsed": 0,
        }
    return {"results": [result]}


def _ordered_results(state: MultiHopGraphState) -> list[dict[str, Any]]:
    order = {
        step["id"]: index
        for index, step in enumerate(state.get("plan", {}).get("steps", []))
    }
    return sorted(
        state.get("results", []),
        key=lambda result: order.get(result["step"]["id"], len(order)),
    )


def _evidence_builder_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    evidence_pack = build_evidence_pack(_ordered_results(state))
    timings = dict(state.get("timings", {}))
    timings["evidence_builder"] = round(time.perf_counter() - started, 3)
    return {"evidence_pack": evidence_pack, "timings": timings}


def _evidence_verifier_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    verification = verify_evidence(
        state.get("plan") or {},
        state.get("evidence_pack") or {},
        _ordered_results(state),
        retry_count=state.get("retry_count", 0),
        attempted_signatures=set(state.get("attempted_retry_signatures", [])),
        max_retries=MAX_EVIDENCE_RETRIES,
    )
    timings = dict(state.get("timings", {}))
    timings["evidence_verifier"] = round(
        timings.get("evidence_verifier", 0)
        + time.perf_counter() - started,
        3,
    )
    return {
        "evidence_verification": verification,
        "retry_steps": verification.get("targeted_steps") or [],
        "timings": timings,
    }


def _route_after_verification(state: MultiHopGraphState) -> str:
    status = (state.get("evidence_verification") or {}).get("status")
    if status == "retry":
        return "retry"
    if _has_financial_steps(state):
        # A composed report must first retain its KPI comparisons and
        # commentary. Specialist narrative/outlook engines enrich that result
        # later instead of replacing the complete financial path.
        if status != "insufficient" or should_generate_financial_report(state["question"]):
            return "comparative"
    if should_verify_outlook(state["question"]):
        # The outlook engine must distinguish missing evidence from a missed
        # target itself; the generic insufficient response cannot do that.
        return "outlook"
    if should_compare_narratives(state["question"]):
        # The narrative engine owns its explicit insufficient-evidence result;
        # it can still expose partial, traceable coverage without inventing an
        # absent theme.
        return "narrative"
    if status == "insufficient":
        if should_verify_management_claim(state["question"]):
            return "claim"
        return "insufficient"
    return "comparative"


def _narrative_consistency_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    llm_calls = list(state.get("llm_calls", []))
    result = generate_narrative_consistency(
        state["question"],
        state.get("evidence_pack") or {},
        state.get("evidence_verification"),
        llm_trace=llm_calls,
    )
    timings = dict(state.get("timings", {}))
    timings["narrative_consistency"] = round(time.perf_counter() - started, 3)
    existing_answer = (state.get("answer") or "").strip()
    answer = result["answer"]
    if existing_answer and existing_answer != answer:
        answer = f"{existing_answer}\n\n{answer}"
    return {
        "answer": answer,
        "narrative_consistency": result,
        "timings": timings,
        "llm_calls": llm_calls,
    }


def _outlook_verification_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    llm_calls = list(state.get("llm_calls", []))
    result = generate_outlook_verification(
        state["question"],
        state.get("evidence_pack") or {},
        state.get("evidence_verification"),
        llm_trace=llm_calls,
    )
    timings = dict(state.get("timings", {}))
    timings["outlook_verification"] = round(time.perf_counter() - started, 3)
    existing_answer = (state.get("answer") or "").strip()
    answer = result["answer"]
    if existing_answer and existing_answer != answer:
        answer = f"{existing_answer}\n\n{answer}"
    return {
        "answer": answer,
        "outlook_verification": result,
        "timings": timings,
        "llm_calls": llm_calls,
    }


def _evidence_retry_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    steps = state.get("retry_steps") or []
    if not steps:
        return {"retry_count": state.get("retry_count", 0) + 1}
    def execute(step):
        try:
            return legacy._execute_step(step)
        except Exception as exc:
            return {
                "step": step,
                "evidence": [f"Étape indisponible : {type(exc).__name__}"],
                "sources": [],
                "tool": {"name": step["kind"], "args": step},
                "elapsed": 0,
            }

    with ThreadPoolExecutor(max_workers=min(legacy.MAX_WORKERS, len(steps))) as pool:
        results = list(pool.map(execute, steps))
    attempted = list(state.get("attempted_retry_signatures", []))
    attempted.extend(step_signature(step) for step in steps)
    timings = dict(state.get("timings", {}))
    timings["evidence_retry"] = round(
        timings.get("evidence_retry", 0) + time.perf_counter() - started,
        3,
    )
    return {
        "results": results,
        "retry_count": state.get("retry_count", 0) + 1,
        "attempted_retry_signatures": list(dict.fromkeys(attempted)),
        "timings": timings,
    }


def _insufficient_response_node(state: MultiHopGraphState) -> dict[str, Any]:
    verification = state.get("evidence_verification") or {}
    evidence_pack = state.get("evidence_pack") or {}
    missing = verification.get("missing_requirements") or {}
    lines = [
        "**Preuves insuffisantes pour une analyse complète.**",
        "",
        verification.get("reason") or "Certaines preuves demandées sont indisponibles.",
    ]
    financial = missing.get("financial") or []
    if financial:
        labels = ", ".join(
            f"{item['subject']} ({item['fiscal_year']})" for item in financial
        )
        lines.append(f"- KPI ou années manquants : {labels}.")
    if missing.get("documentary"):
        lines.append(
            "- Recherche documentaire sans passage suffisamment traçable : "
            + ", ".join(missing["documentary"])
            + "."
        )
    if missing.get("external"):
        lines.append(
            "- Données externes indisponibles : "
            + ", ".join(missing["external"])
            + "."
        )
    if verification.get("invalid_sources"):
        lines.append("- Certaines preuves ne possèdent pas une provenance documentaire complète.")
    candidates = evidence_pack.get("candidate_sources") or []
    if candidates:
        lines.extend(["", "**Références retrouvées, mais non validées comme preuves exactes :**"])
        seen = set()
        for source in candidates[:5]:
            label = source.get("document") or "Document non nommé"
            page = source.get("page")
            reference = f"{label}, page {page}" if page else label
            if reference in seen:
                continue
            seen.add(reference)
            lines.append(f"- **{reference}** : source candidate à vérifier.")
    lines.extend([
        "",
        "Le système n'a pas complété ces éléments par estimation et n'a pas demandé au modèle de les inventer.",
    ])
    return {"answer": "\n".join(lines)}


def _comparative_analysis_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    analysis = build_comparative_analysis(
        state["question"],
        state.get("evidence_pack") or {},
        search_done=state.get("comparative_search_done", False),
    )
    analysis["executed_search_count"] = state.get("comparative_search_count", 0)
    timings = dict(state.get("timings", {}))
    timings["comparative_analysis"] = round(
        timings.get("comparative_analysis", 0) + time.perf_counter() - started,
        3,
    )
    return {
        "comparative_analysis": analysis,
        "comparative_search_steps": analysis.get("targeted_search_steps") or [],
        "timings": timings,
    }


def _route_after_comparative_analysis(state: MultiHopGraphState) -> str:
    if (state.get("comparative_analysis") or {}).get("status") == "not_available":
        return "unavailable"
    if state.get("comparative_search_steps") and not state.get("comparative_search_done"):
        return "targeted_retrieval"
    if should_generate_financial_report(state["question"]):
        return "commentary"
    claim_intent = management_claim_intent(state["question"])
    if claim_intent["required"] and not claim_intent["augment_existing_analysis"]:
        return "claim_verification"
    return "commentary"


def _comparative_unavailable_node(state: MultiHopGraphState) -> dict[str, Any]:
    analysis = state.get("comparative_analysis") or {}
    kind = analysis.get("comparison_type")
    labels = {
        "budget_vs_actual": "Budget/Réalisé",
        "forecast_vs_actual": "Forecast/Réalisé",
        "budget_forecast_vs_actual": "Budget/Forecast/Réalisé",
    }
    label = labels.get(kind, "Budget/Forecast/Réalisé")
    answer = (
            f"**Comparaison {label} indisponible.**\n\n"
            "Les rapports annuels indexés contiennent les résultats réalisés, mais les "
            "données budgétaires et/ou les prévisions financières demandées n'ont pas été "
            "trouvées dans les sources disponibles. Le système ne peut donc pas calculer "
            "ni expliquer ces écarts de manière fiable. Si des documents budgétaires ou "
            "prévisionnels sont ajoutés, cette comparaison pourra être effectuée automatiquement."
        )
    return {
        "answer": answer,
        # This is a terminal business decision, not an incomplete chart request.
        # Supplying the final chart contract here prevents the generic chart
        # node and the frontend picker from offering unusable choices.
        "chart_result": {
            "answer": answer,
            "series": None,
            "chart_choice_needed": False,
        },
    }


def _comparative_retrieval_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    steps = state.get("comparative_search_steps") or []

    def execute(step):
        try:
            return legacy._execute_step(step)
        except Exception as exc:
            return {
                "step": step,
                "evidence": [f"Étape indisponible : {type(exc).__name__}"],
                "sources": [],
                "tool": {"name": step["kind"], "args": step},
                "elapsed": 0,
            }

    if steps:
        with ThreadPoolExecutor(max_workers=min(legacy.MAX_WORKERS, len(steps))) as pool:
            results = list(pool.map(execute, steps))
    else:
        results = []
    timings = dict(state.get("timings", {}))
    timings["comparative_targeted_retrieval"] = round(
        time.perf_counter() - started,
        3,
    )
    return {
        "results": results,
        "comparative_search_done": True,
        "comparative_search_count": (
            state.get("comparative_search_count", 0) + len(steps)
        ),
        "timings": timings,
    }


def _financial_commentary_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    llm_calls = list(state.get("llm_calls", []))
    commentary = generate_financial_commentary(
        state["question"],
        state.get("evidence_pack") or {},
        state.get("evidence_verification"),
        state.get("comparative_analysis"),
        llm_trace=llm_calls,
    )
    timings = dict(state.get("timings", {}))
    timings["financial_commentary"] = round(time.perf_counter() - started, 3)
    return {
        "answer": commentary["answer"],
        "commentary": commentary,
        "timings": timings,
        "llm_calls": llm_calls,
    }


def _route_after_financial_commentary(state: MultiHopGraphState) -> str:
    if should_verify_management_claim(state["question"]):
        return "management_claim_verification"
    if should_compare_narratives(state["question"]):
        return "narrative_consistency"
    if should_verify_outlook(state["question"]):
        return "outlook_verification"
    if (
        should_generate_executive_summary(state["question"])
        or should_generate_financial_report(state["question"])
    ):
        return "executive_summary"
    return "chart"


def _management_claim_verification_node(
    state: MultiHopGraphState,
) -> dict[str, Any]:
    started = time.perf_counter()
    llm_calls = list(state.get("llm_calls", []))
    result = generate_management_claim_verification(
        state["question"],
        state.get("evidence_pack") or {},
        state.get("evidence_verification"),
        llm_trace=llm_calls,
    )
    existing_answer = (state.get("answer") or "").strip()
    answer = result["answer"]
    if existing_answer and existing_answer != answer:
        answer = f"{existing_answer}\n\n{answer}"
    timings = dict(state.get("timings", {}))
    timings["management_claim_verification"] = round(
        time.perf_counter() - started,
        3,
    )
    return {
        "answer": answer,
        "management_claim_verification": result,
        "timings": timings,
        "llm_calls": llm_calls,
    }


def _route_after_management_claim_verification(
    state: MultiHopGraphState,
) -> str:
    if should_compare_narratives(state["question"]):
        return "narrative_consistency"
    if should_verify_outlook(state["question"]):
        return "outlook_verification"
    if (
        should_generate_executive_summary(state["question"])
        or should_generate_financial_report(state["question"])
    ):
        return "executive_summary"
    return "chart"


def _route_after_narrative_consistency(state: MultiHopGraphState) -> str:
    if should_verify_outlook(state["question"]):
        return "outlook_verification"
    if (
        should_generate_executive_summary(state["question"])
        or should_generate_financial_report(state["question"])
    ):
        return "executive_summary"
    return "chart"


def _route_after_outlook_verification(state: MultiHopGraphState) -> str:
    if (
        should_generate_executive_summary(state["question"])
        or should_generate_financial_report(state["question"])
    ):
        return "executive_summary"
    return "chart"


def _executive_summary_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    llm_calls = list(state.get("llm_calls", []))
    summary = generate_executive_summary(
        state["question"],
        state.get("commentary") or {},
        state.get("evidence_verification"),
        state.get("comparative_analysis"),
        state.get("evidence_pack"),
        llm_trace=llm_calls,
    )
    timings = dict(state.get("timings", {}))
    timings["executive_summary"] = round(time.perf_counter() - started, 3)
    return {
        "answer": summary["answer"],
        "executive_summary": summary,
        "timings": timings,
        "llm_calls": llm_calls,
    }


def _route_after_executive_summary(state: MultiHopGraphState) -> str:
    if should_generate_financial_report(state["question"]):
        chart_details = state.get("plan", {}).get("chart")
        if chart_details:
            return "chart"
        return "financial_report"
    return "chart"


def _align_comparative_chart_series(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Align heterogeneous KPI series on observed common years only."""
    if not series:
        return []
    label_sets = [set(item.get("labels") or []) for item in series]
    common = set.intersection(*label_sets) if label_sets else set()
    ordered = [label for label in series[0].get("labels") or [] if label in common]
    if len(ordered) < 2:
        return series
    aligned = []
    for item in series:
        values_by_label = dict(zip(item.get("labels") or [], item.get("values") or []))
        aligned.append({
            **item,
            "labels": ordered,
            "values": [values_by_label[label] for label in ordered],
        })
    return aligned


def _compatible_comparative_chart_series(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Avoid plotting monetary amounts and percentage ratios on one axis."""
    ratio_metrics = {"roe", "roa", "operating_margin", "net_margin", "ebitda_margin"}
    monetary = [item for item in series if item.get("metric") not in ratio_metrics]
    return monetary if len(monetary) >= 2 and len(monetary) != len(series) else series


def _chart_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    chart_details = state.get("plan", {}).get("chart")
    comparative_series = (
        state.get("comparative_analysis") or {}
    ).get("chart_data") or []
    if chart_details and len(comparative_series) > 1:
        chart_series = _compatible_comparative_chart_series(
            _align_comparative_chart_series(comparative_series)
        )
        chart_type = chart_details.get("chart_type")
        colors = chart_details.get("colors") or []
        if chart_type not in {"line", "bar"} or len(colors) < len(chart_series):
            chart_result = {
                "answer": (
                    f"{state['answer']}\n\nChoisissez un graphique en courbes ou en barres "
                    "et une couleur par indicateur."
                ),
                "series": comparative_series,
                "chart_choice_needed": True,
            }
        else:
            rendered = legacy.t.comparative_chart_tool(
                chart_type,
                chart_series,
                title="Comparaison des indicateurs HPS",
                colors=colors,
            )
            if rendered.get("error"):
                chart_result = {
                    "answer": f"{state['answer']}\n\nImpossible de générer le graphique : {rendered['error']}",
                    "series": comparative_series,
                    "chart_choice_needed": False,
                }
            else:
                chart_result = {
                    "answer": f"{state['answer']}\n\n**Visualisation**\n\n![Graphique]({rendered['path']})",
                    "series": comparative_series,
                    "chart_choice_needed": False,
                    "tool": {
                        "name": "chart_tool",
                        "args": {
                            **chart_details,
                            "multi_series": True,
                            "metrics": [item["metric"] for item in chart_series],
                        },
                    },
                }
    else:
        chart_result = legacy._apply_chart(
            state["question"],
            state["answer"],
            _ordered_results(state),
            chart_details,
            evidence_pack=state.get("evidence_pack"),
        )
    timings = dict(state.get("timings", {}))
    timings["chart"] = round(time.perf_counter() - started, 3)
    return {"chart_result": chart_result, "timings": timings}


def _route_after_chart(state: MultiHopGraphState) -> str:
    if should_generate_financial_report(state["question"]):
        return "financial_report"
    return END


def _financial_report_node(state: MultiHopGraphState) -> dict[str, Any]:
    started = time.perf_counter()
    llm_calls = list(state.get("llm_calls", []))
    report = prepare_financial_report(
        state["question"],
        commentary=state.get("commentary"),
        executive_summary=state.get("executive_summary"),
        comparative_analysis=state.get("comparative_analysis"),
        evidence_pack=state.get("evidence_pack"),
        evidence_verification=state.get("evidence_verification"),
        chart_result=state.get("chart_result"),
        management_claim_verification=state.get("management_claim_verification"),
        narrative_consistency=state.get("narrative_consistency"),
        outlook_verification=state.get("outlook_verification"),
    )
    timings = dict(state.get("timings", {}))
    timings["financial_report"] = round(time.perf_counter() - started, 3)
    return {
        "answer": report["answer"],
        "financial_report": report,
        "chart_result": {
            **(state.get("chart_result") or {}),
            "answer": report["answer"],
        },
        "timings": timings,
        "llm_calls": llm_calls,
    }


def build_stategraph():
    """Compile the experimental graph without persistence."""
    workflow = StateGraph(MultiHopGraphState)
    workflow.add_node("plan", _plan_node)
    workflow.add_node("execute_step", _execute_step_node)
    workflow.add_node("evidence_builder", _evidence_builder_node)
    workflow.add_node("verify_evidence", _evidence_verifier_node)
    workflow.add_node("retry_evidence", _evidence_retry_node)
    workflow.add_node("insufficient_response", _insufficient_response_node)
    workflow.add_node("comparative_analysis", _comparative_analysis_node)
    workflow.add_node("comparative_retrieval", _comparative_retrieval_node)
    workflow.add_node("comparative_unavailable", _comparative_unavailable_node)
    workflow.add_node("financial_commentary", _financial_commentary_node)
    workflow.add_node(
        "management_claim_verification",
        _management_claim_verification_node,
    )
    workflow.add_node("narrative_consistency", _narrative_consistency_node)
    workflow.add_node("outlook_verification", _outlook_verification_node)
    workflow.add_node("executive_summary", _executive_summary_node)
    workflow.add_node("chart", _chart_node)
    workflow.add_node("financial_report", _financial_report_node)
    workflow.add_edge(START, "plan")
    workflow.add_conditional_edges("plan", _dispatch_steps)
    workflow.add_edge("execute_step", "evidence_builder")
    workflow.add_edge("evidence_builder", "verify_evidence")
    workflow.add_conditional_edges(
        "verify_evidence",
        _route_after_verification,
        {
            "retry": "retry_evidence",
            "comparative": "comparative_analysis",
            "insufficient": "insufficient_response",
            "claim": "management_claim_verification",
            "narrative": "narrative_consistency",
            "outlook": "outlook_verification",
        },
    )
    workflow.add_edge("retry_evidence", "evidence_builder")
    workflow.add_conditional_edges(
        "comparative_analysis",
        _route_after_comparative_analysis,
        {
            "targeted_retrieval": "comparative_retrieval",
            "claim_verification": "management_claim_verification",
            "commentary": "financial_commentary",
            "unavailable": "comparative_unavailable",
        },
    )
    workflow.add_conditional_edges(
        "narrative_consistency",
        _route_after_narrative_consistency,
        {
            "outlook_verification": "outlook_verification",
            "executive_summary": "executive_summary",
            "chart": "chart",
        },
    )
    workflow.add_conditional_edges(
        "outlook_verification",
        _route_after_outlook_verification,
        {"executive_summary": "executive_summary", "chart": "chart"},
    )
    workflow.add_edge("comparative_retrieval", "evidence_builder")
    workflow.add_edge("comparative_unavailable", END)
    workflow.add_edge("insufficient_response", "chart")
    workflow.add_conditional_edges(
        "financial_commentary",
        _route_after_financial_commentary,
        {
            "management_claim_verification": "management_claim_verification",
            "narrative_consistency": "narrative_consistency",
            "outlook_verification": "outlook_verification",
            "executive_summary": "executive_summary",
            "chart": "chart",
        },
    )
    workflow.add_conditional_edges(
        "management_claim_verification",
        _route_after_management_claim_verification,
        {
            "narrative_consistency": "narrative_consistency",
            "outlook_verification": "outlook_verification",
            "executive_summary": "executive_summary",
            "chart": "chart",
        },
    )
    workflow.add_conditional_edges(
        "executive_summary",
        _route_after_executive_summary,
        {
            "chart": "chart",
            "financial_report": "financial_report",
        },
    )
    workflow.add_conditional_edges(
        "chart",
        _route_after_chart,
        {
            "financial_report": "financial_report",
            END: END,
        },
    )
    workflow.add_edge("financial_report", END)
    return workflow.compile()


STATEGRAPH_MULTIHOP = build_stategraph()


def run_stategraph_multihop_workflow(question: str):
    """Run the isolated StateGraph and return the legacy response contract."""
    started = time.perf_counter()
    state = STATEGRAPH_MULTIHOP.invoke(
        {
            "question": question,
            "results": [],
            "llm_calls": [],
            "retry_count": 0,
            "attempted_retry_signatures": [],
            "comparative_search_done": False,
            "comparative_search_count": 0,
        },
        config={"max_concurrency": legacy.MAX_WORKERS},
    )
    plan = state.get("plan") or {}
    if not plan:
        return None

    results = _ordered_results(state)
    chart_result = state["chart_result"]
    evidence_pack = state.get("evidence_pack") or build_evidence_pack(results)
    comparative = state.get("comparative_analysis") or {}
    unavailable = comparative.get("status") == "not_available"
    sources = [] if unavailable else response_sources(evidence_pack)

    tools = [{"name": "multi_hop_planner", "args": {"objective": plan["objective"]}}]
    if not unavailable:
        tools.extend(result["tool"] for result in results)
    verification = state.get("evidence_verification") or {}
    if verification:
        tools.append({
            "name": "evidence_verifier",
            "args": {
                "status": verification.get("status"),
                "coverage": verification.get("coverage"),
                "confidence": verification.get("confidence"),
                "retry_count": verification.get("retry_count", 0),
            },
        })
    commentary = state.get("commentary")
    claim_verification = state.get("management_claim_verification")
    narrative_consistency = state.get("narrative_consistency")
    outlook_verification = state.get("outlook_verification")
    executive_summary = state.get("executive_summary")
    financial_report = state.get("financial_report")
    if comparative:
        tools.append({
            "name": "comparative_analysis_engine",
            "args": {
                "comparison_type": comparative.get("comparison_type"),
                "status": comparative.get("status"),
                "metric_count": len(comparative.get("metrics") or []),
                "targeted_search_count": comparative.get("executed_search_count", 0),
                "search_done": comparative.get("search_done", False),
            },
        })
    if commentary:
        tools.append({
            "name": "financial_commentary_engine",
            "args": {
                "detail_level": commentary.get("detail_level"),
                "mode": commentary.get("mode"),
            },
        })
    if claim_verification:
        tools.append({
            "name": "management_claim_verification_engine",
            "args": {
                "status": claim_verification.get("status"),
                "overall_verdict": claim_verification.get("overall_verdict"),
                "claim_count": len(claim_verification.get("claims") or []),
                "mode": claim_verification.get("mode"),
            },
        })
    if narrative_consistency:
        tools.append({
            "name": "narrative_consistency_engine",
            "args": {
                "status": narrative_consistency.get("status"),
                "overall_status": narrative_consistency.get("overall_status"),
                "theme_count": len(narrative_consistency.get("comparisons") or []),
                "mode": narrative_consistency.get("mode"),
            },
        })
    if outlook_verification:
        tools.append({
            "name": "outlook_verification_engine",
            "args": {
                "status": outlook_verification.get("status"),
                "overall_status": outlook_verification.get("overall_status"),
                "assessment_count": len(outlook_verification.get("assessments") or []),
                "mode": outlook_verification.get("mode"),
            },
        })
    if executive_summary:
        tools.append({
            "name": "executive_summary_engine",
            "args": {
                "mode": executive_summary.get("mode"),
                "guard_issues": executive_summary.get("guard_issues") or [],
            },
        })
    if financial_report:
        report_plan = (financial_report.get("brief") or {}).get("report_plan") or {}
        if report_plan:
            tools.append({
                "name": "report_planner",
                "args": {
                    "status": report_plan.get("status"),
                    "audience": (report_plan.get("options") or {}).get("audience"),
                    "detail_level": (report_plan.get("options") or {}).get("detail_level"),
                    "section_count": len(report_plan.get("sections") or []),
                    "human_validation_required": (
                        report_plan.get("options") or {}
                    ).get("human_validation_required"),
                },
            })
        if financial_report.get("mode") != "awaiting_human_validation":
            tools.append({
                "name": "financial_report_generator",
                "args": {
                    "mode": financial_report.get("mode"),
                    "section_count": (financial_report.get("answer") or "").count("\n## "),
                },
            })
    if chart_result.get("tool"):
        tools.append(chart_result["tool"])

    timings = dict(state.get("timings", {}))
    timings["parallel_execution"] = round(
        max((result.get("elapsed", 0) for result in results), default=0), 3
    )
    timings["individual_steps"] = {
        result["step"]["id"]: result.get("elapsed", 0) for result in results
    }
    timings["total"] = round(time.perf_counter() - started, 3)

    return {
        "answer": chart_result["answer"],
        "sources": sources,
        "tools": tools,
        "series": None if unavailable else chart_result.get("series"),
        "chart_choice_needed": False if unavailable else chart_result.get("chart_choice_needed", False),
        "workflow": {
            "type": "stategraph_multi_hop",
            "plan": plan,
            "evidence_pack": evidence_pack,
            "evidence_verification": verification,
            "commentary": commentary,
            "management_claim_verification": claim_verification,
            "narrative_consistency": narrative_consistency,
            "outlook_verification": outlook_verification,
            "executive_summary": executive_summary,
            "financial_report": financial_report,
            "comparative_analysis": comparative,
            "timings": timings,
            "llm_calls": state.get("llm_calls", []),
        },
    }
