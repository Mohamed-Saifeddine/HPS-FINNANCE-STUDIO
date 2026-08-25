"""Evidence-first multi-hop analysis for complex relationship questions.

The LLM is used twice: once to produce a small, validated retrieval plan and
once to synthesize the collected evidence. Retrieval/calculation steps are
executed concurrently and never delegated to free-form agent reasoning.
"""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from documents.models import FinancialMetric
from documents.services.agent import tools as t
from documents.services.agent.evidence_builder import (
    build_evidence_pack,
    response_sources,
)
from documents.services.agent.analysis_workflow import (
    METRIC_DESCRIPTIONS,
    METRIC_LABELS,
)
from documents.services.agent.quantitative_workflow import parse_chart_request
from documents.services.agent.llm_gateway import LLMProviderError, chat
from documents.services.agent.prompt_registry import render_prompt

MAX_STEPS = 6
MAX_WORKERS = max(1, int(os.environ.get("MULTIHOP_MAX_WORKERS", "6")))

_RELATION_RE = re.compile(
    r"quel(?:s)?\s+liens?|relation|corr[ée]lation|impact|influenc|affect|contribu|"
    r"\bliens?\b|expliqu\w*\s+(?:comment|pourquoi)|cons[ée]quence|"
    r"comment\s+.+\s+(?:soutien|soutient|agit|favoris)",
    re.IGNORECASE,
)
_COMPLEX_TOPICS = (
    re.compile(r"acquisition|croissance\s+externe|fusion|int[ée]gration", re.I),
    re.compile(r"international|g[ée]ograph|export|implantation|march[ée]", re.I),
    re.compile(r"saas|revenu\w*\s+r[ée]current|on-premise", re.I),
    re.compile(r"recherche\s*(?:et|&)\s*d[ée]veloppement|\br\s*&\s*d\b|powercard|innovation", re.I),
    re.compile(r"cyber|s[ée]curit[ée]|continuit[ée]|confiance|client", re.I),
    re.compile(r"risqu|gouvernance|\brse\b|\besg\b|strat[ée]gi", re.I),
    re.compile(r"chiffre d.affaires|revenu|rentabilit|marge|ebitda|\bebit\b|dette|cash|tr[ée]sorerie", re.I),
    re.compile(r"cours|capitalisation|bours|valorisation|dividende|\bper\b|p/e", re.I),
)
_METRIC_GROUNDING = {
    "revenue": re.compile(r"chiffre d.affaires|revenu|croissance", re.I),
    "net_income": re.compile(r"r[ée]sultat net|b[ée]n[ée]fice net", re.I),
    "ebitda": re.compile(r"\bebitda\b", re.I),
    "ebit": re.compile(r"\bebit\b|r[ée]sultat d.exploitation|r[ée]sultat op[ée]rationnel", re.I),
    "assets": re.compile(r"actif", re.I),
    "liabilities": re.compile(r"passif|dettes? totales?", re.I),
    "equity": re.compile(r"capitaux propres|fonds propres", re.I),
    "cash_flow": re.compile(r"cash.?flow|flux de tr[ée]sorerie", re.I),
    "cash": re.compile(r"tr[ée]sorerie|disponibilit[ée]s", re.I),
    "working_capital": re.compile(r"fonds de roulement|working capital", re.I),
    "net_debt": re.compile(r"endettement|dette(?: financi[èe]re)? nette|net debt", re.I),
    "roe": re.compile(r"\broe\b|rentabilit[ée] des capitaux propres", re.I),
    "roa": re.compile(r"\broa\b|rentabilit[ée] des actifs", re.I),
    "operating_margin": re.compile(r"marge op[ée]rationnelle|marge d.exploitation", re.I),
    "net_margin": re.compile(r"marge nette", re.I),
    "ebitda_margin": re.compile(r"marge (?:d.)?ebitda", re.I),
}
_MARKET_GROUNDING = re.compile(
    r"cours|action|capitalisation|bours|march[ée]\s+boursier|dividende|\bper\b|p/e|beta",
    re.I,
)
_VALUATION_GROUNDING = re.compile(r"ev\s*/?\s*ebitda|altman|z-score|score\s+z", re.I)


def should_use_multihop(question):
    """Return True only for questions that ask for a relationship to analyse."""
    question = question or ""
    from documents.services.agent.outlook_verification import should_verify_outlook

    if should_verify_outlook(question):
        return True
    from documents.services.agent.financial_report_generator import (
        should_generate_financial_report,
    )

    if should_generate_financial_report(question):
        return True
    from documents.services.agent.management_claim_verification import (
        should_verify_management_claim,
    )

    if should_verify_management_claim(question):
        return True
    from documents.services.agent.narrative_consistency import (
        should_compare_narratives,
    )

    if should_compare_narratives(question):
        return True
    if not _RELATION_RE.search(question):
        return False
    topic_count = sum(bool(pattern.search(question)) for pattern in _COMPLEX_TOPICS)
    if topic_count >= 2:
        return True

    # The lexical topic families above intentionally stay conservative, but a
    # relationship can also involve two structured evidence streams from the
    # same broad topic (for example revenue + ROE) or one KPI + current market
    # data. QueryNormalizer gives us that distinction without an LLM call.
    from documents.services.agent.query_normalizer import normalize_query

    requirements = normalize_query(question)
    if requirements.get("relation_type") not in {
        "influence", "causality", "correlation",
    }:
        return False
    evidence_streams = len(requirements.get("metrics", []))
    evidence_streams += int(bool(requirements.get("requires_documentary_data")))
    evidence_streams += int(bool(requirements.get("requires_market_data")))
    evidence_streams += int(bool(requirements.get("requires_valuation")))
    return evidence_streams >= 2


def _chat(messages, *, max_tokens, temperature=0, purpose="synthesis", trace=None):
    result = chat(
        messages,
        purpose=purpose,
        max_tokens=max_tokens,
        temperature=temperature,
        json_mode=purpose == "planner",
    )
    if trace is not None:
        trace.append(result.trace())
    return result.content


def _parse_json(content):
    cleaned = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE)
    return json.loads(cleaned)


def _explicit_years(question):
    years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", question or "")]
    years = list(dict.fromkeys(years))
    if len(years) == 2 and re.search(r"entre|de\s+\d{4}\s+[àa]|from|between", question, re.I):
        start, end = sorted(years)
        if end - start <= 20:
            return list(range(start, end + 1))
    return years


def _latest_metric_years(metric, count=5):
    years = list(
        FinancialMetric.objects.filter(
            metric_name=metric,
            reliable=True,
            extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
        )
        .order_by("-year")
        .values_list("year", flat=True)
        .distinct()[:count]
    )
    return sorted(years)


def build_multihop_plan(question, llm_trace=None):
    """Ask the model for atomic evidence tasks, then enforce a strict allow-list."""
    metrics = ", ".join(sorted(METRIC_DESCRIPTIONS))
    years = _explicit_years(question)
    prompt = render_prompt(
        "multi_hop_planner",
        MAX_STEPS=MAX_STEPS,
        METRICS=metrics,
        YEARS=years or "non précisées",
        QUESTION=question,
    )
    raw = _parse_json(_chat(
        [{"role": "user", "content": prompt}],
        max_tokens=480,
        temperature=0,
        purpose="planner",
        trace=llm_trace,
    ))
    allowed_kinds = {"document_search", "financial_series", "market_snapshot", "valuation"}
    requested_years = years
    steps = []
    seen = set()
    for index, candidate in enumerate(raw.get("steps") or []):
        if not isinstance(candidate, dict) or candidate.get("kind") not in allowed_kinds:
            continue
        kind = candidate["kind"]
        step = {"id": str(candidate.get("id") or f"step_{index + 1}"), "kind": kind}
        if step["id"] in seen:
            step["id"] = f"step_{index + 1}"
        seen.add(step["id"])
        if kind == "document_search":
            query = str(candidate.get("query") or "").strip()
            if len(query) < 8:
                continue
            step["query"] = query
            step["years"] = requested_years or [
                int(y) for y in candidate.get("years", [])
                if isinstance(y, int) and 2000 <= y <= 2030
            ]
        elif kind == "financial_series":
            metric = candidate.get("metric")
            grounding = _METRIC_GROUNDING.get(metric)
            if metric not in METRIC_DESCRIPTIONS or not grounding or not grounding.search(question):
                continue
            step["metric"] = metric
            step["years"] = requested_years or [
                int(y) for y in candidate.get("years", [])
                if isinstance(y, int) and 2000 <= y <= 2030
            ] or _latest_metric_years(metric)
        elif kind == "market_snapshot" and not _MARKET_GROUNDING.search(question):
            continue
        elif kind == "valuation" and not _VALUATION_GROUNDING.search(question):
            continue
        steps.append(step)
        if len(steps) == MAX_STEPS:
            break
    if len(steps) < 2:
        return None
    return {
        "objective": str(raw.get("objective") or question),
        "steps": steps,
        "chart": parse_chart_request(question),
    }


def _source_from_item(item, *, verified=False):
    if item.get("document_id") is None or item.get("page") is None:
        return None
    return {
        "document_id": item.get("document_id"),
        "page": item.get("page"),
        "year": item.get("year"),
        "source": item.get("source"),
        "quote": item.get("quote") or item.get("text") or "",
        "section": item.get("section"),
        "rank": item.get("rank"),
        "verified": bool(item.get("verified", verified)),
    }


def _execute_document(step):
    hits = t.retriever_tool(
        query=step["query"], years=step.get("years") or None, top_k=3
    )
    evidence = []
    sources = []
    for hit in hits:
        evidence.append(
            f"[{hit['source']}, p. {hit['page']}] "
            f"{' '.join((hit.get('text') or '').split())[:1200]}"
        )
        source = _source_from_item(hit)
        if source:
            sources.append(source)
    return {"step": step, "evidence": evidence, "sources": sources}


def _format_metric(metric, value):
    if metric in {"roe", "roa", "operating_margin", "net_margin", "ebitda_margin"}:
        return f"{float(value):.2f} %"
    return f"{float(value) / 1_000_000:.1f} M MAD"


def _execute_financial(step):
    metric = step["metric"]
    years = step.get("years") or _latest_metric_years(metric)
    raw_series = t.financial_series_tool(METRIC_DESCRIPTIONS.get(metric, metric), years)
    candidate_sources = list(getattr(raw_series, "candidate_sources", []))
    series = sorted(raw_series, key=lambda item: item["year"])
    evidence = []
    sources = []
    for item in series:
        evidence.append(
            f"{METRIC_LABELS.get(metric, metric)} {item['year']} = "
            f"{_format_metric(metric, item['value'])} "
            f"[{item['source']}, p. {item['page']}]"
        )
        source = _source_from_item(item, verified=True)
        if source:
            sources.append(source)
    found = {item["year"] for item in series}
    missing = [year for year in years if year not in found]
    calculations = []
    calculation_records = []

    def add_change(first, last, *, include_cagr=False):
        absolute_change = last["value"] - first["value"]
        calculations.append(
            f"{METRIC_LABELS.get(metric, metric)} — Variation absolue calculée de "
            f"{first['year']} à {last['year']} : {_format_metric(metric, absolute_change)}"
        )
        calculation_records.append({
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "calculation": "absolute_change",
            "start_year": first["year"],
            "end_year": last["year"],
            "value": float(absolute_change),
            "display_value": _format_metric(metric, absolute_change),
            "formula": "end_value - start_value",
        })
        same_positive_sign = first["value"] > 0 and last["value"] > 0
        if same_positive_sign:
            growth = (last["value"] - first["value"]) / abs(first["value"]) * 100
            calculations.append(
                f"{METRIC_LABELS.get(metric, metric)} — Variation calculée de "
                f"{first['year']} à {last['year']} : {growth:+.2f} %"
            )
            calculation_records.append({
                "metric": metric,
                "label": METRIC_LABELS.get(metric, metric),
                "calculation": "percentage_change",
                "start_year": first["year"],
                "end_year": last["year"],
                "value": round(growth, 4),
                "display_value": f"{growth:+.2f} %",
                "direction": "hausse" if growth > 0 else "baisse" if growth < 0 else "stable",
                "magnitude": round(abs(growth), 4),
                "display_magnitude": f"{abs(growth):.2f} %",
                "formula": "(end_value - start_value) / abs(start_value) * 100",
            })
        if include_cagr:
            periods = last["year"] - first["year"]
            if periods > 0 and same_positive_sign:
                cagr = ((last["value"] / first["value"]) ** (1 / periods) - 1) * 100
                calculations.append(
                    f"{METRIC_LABELS.get(metric, metric)} — CAGR calculé sur "
                    f"{periods} ans : {cagr:+.2f} %"
                )
                calculation_records.append({
                    "metric": metric,
                    "label": METRIC_LABELS.get(metric, metric),
                    "calculation": "cagr",
                    "start_year": first["year"],
                    "end_year": last["year"],
                    "periods": periods,
                    "value": round(cagr, 4),
                    "display_value": f"{cagr:+.2f} %",
                    "direction": "hausse" if cagr > 0 else "baisse" if cagr < 0 else "stable",
                    "magnitude": round(abs(cagr), 4),
                    "display_magnitude": f"{abs(cagr):.2f} %",
                    "formula": "(end_value / start_value) ** (1 / periods) - 1",
                })
            elif first["value"] <= 0 or last["value"] <= 0:
                calculations.append(
                    f"{METRIC_LABELS.get(metric, metric)} — variation en pourcentage "
                    "et CAGR non calculés : la série traverse zéro ou possède une "
                    "valeur de départ non positive."
                )

    if not missing and len(series) >= 2:
        first, last = series[0], series[-1]
        add_change(first, last, include_cagr=True)
        if len(series) > 2:
            for previous, current in zip(series, series[1:]):
                add_change(previous, current)
    if missing:
        calculations.append(f"Années sans donnée validée : {', '.join(map(str, missing))}")
    return {
        "step": step,
        "evidence": evidence + calculations,
        "sources": sources,
        "series": series,
        "calculation_records": calculation_records,
        "candidate_sources": candidate_sources,
    }


def _execute_step(step):
    started = time.perf_counter()
    if step["kind"] == "document_search":
        result = _execute_document(step)
        tool_name = "retriever_tool"
    elif step["kind"] == "financial_series":
        result = _execute_financial(step)
        tool_name = "financial_series_tool"
    elif step["kind"] == "market_snapshot":
        data = t.market_data_tool()
        result = {
            "step": step,
            "data": data,
            "evidence": [json.dumps(data, ensure_ascii=False)],
            "sources": [],
        }
        tool_name = "market_data_tool"
    else:
        data = t.valuation_tool()
        result = {
            "step": step,
            "data": data,
            "evidence": [json.dumps(data, ensure_ascii=False)],
            "sources": [],
        }
        tool_name = "valuation_tool"
    result["tool"] = {"name": tool_name, "args": {k: v for k, v in step.items() if k != "id"}}
    result["elapsed"] = round(time.perf_counter() - started, 3)
    return result


def _fallback_answer(question, results):
    lines = ["**Analyse multi-étapes :**", ""]
    for result in results:
        lines.append(f"**{result['step']['id']}**")
        lines.extend(f"- {item}" for item in result.get("evidence", []))
        lines.append("")
    lines.append("La synthèse automatique n'a pas été disponible ; les preuves récupérées sont présentées sans interprétation supplémentaire.")
    return "\n".join(lines)


def _synthesize(question, results, evidence_pack=None, llm_trace=None):
    evidence_pack = evidence_pack or build_evidence_pack(results)
    prompt = render_prompt(
        "multi_hop_synthesis",
        QUESTION=question,
        EVIDENCE_PACK=json.dumps(evidence_pack, ensure_ascii=False),
    )
    try:
        return _chat(
            [{"role": "user", "content": prompt}],
            max_tokens=1200,
            temperature=0,
            purpose="synthesis",
            trace=llm_trace,
        )
    except (requests.RequestException, LLMProviderError, KeyError, TypeError):
        return _fallback_answer(question, results)


def _chart_series(results, question, evidence_pack=None):
    financial = [result for result in results if result["step"]["kind"] == "financial_series"]
    if not financial:
        return None
    requested_metric = t._canonical_metric(question)
    selected = next(
        (result for result in financial if result["step"].get("metric") == requested_metric),
        financial[0] if len(financial) == 1 else None,
    )
    if not selected:
        return None
    metric = selected["step"]["metric"]
    requested_years = selected["step"].get("years") or []
    if evidence_pack is not None:
        usable_facts = [
            fact for fact in evidence_pack.get("facts", [])
            if fact.get("subject") == metric and fact.get("usable")
        ]
        by_year = {}
        for fact in usable_facts:
            by_year.setdefault(fact["fiscal_year"], []).append(fact)
        # A chart must represent one homogeneous series. Multiple scopes for
        # the same year require an explicit user choice instead of an arbitrary
        # value selection.
        if any(len(facts) != 1 for facts in by_year.values()):
            return None
        series = [
            {"year": year, "value": facts[0]["value"]}
            for year, facts in sorted(by_year.items())
        ]
    else:
        series = selected.get("series") or []
    found_years = {entry["year"] for entry in series}
    missing = [year for year in requested_years if year not in found_years]
    return {
        "metric": metric,
        "labels": [str(entry["year"]) for entry in series],
        "values": [float(entry["value"]) for entry in series],
        "title": METRIC_LABELS.get(metric, metric),
        "ylabel": METRIC_LABELS.get(metric, metric),
        "missing": missing,
    }


def _chart_table(series):
    lines = [
        f"**Série retenue pour le graphique — {series['title']} :**",
        "",
        f"| Année | {series['title']} |",
        "|---:|---:|",
    ]
    lines.extend(
        f"| {label} | {_format_metric(series['metric'], value)} |"
        for label, value in zip(series["labels"], series["values"])
    )
    return "\n".join(lines)


def _apply_chart(question, answer, results, chart_details, evidence_pack=None):
    """Render the dependent chart hop, or expose the exact series for a follow-up."""
    if not chart_details:
        return {"answer": answer, "chart_choice_needed": False}
    series = _chart_series(results, question, evidence_pack=evidence_pack)
    if not series:
        return {
            "answer": f"{answer}\n\nAucune série financière unique n'a pu être déterminée pour le graphique. Précisez le KPI à représenter.",
            "chart_choice_needed": False,
        }
    if series["missing"]:
        missing = ", ".join(map(str, series["missing"]))
        return {
            "answer": f"{answer}\n\n{_chart_table(series)}\n\nGraphique non généré : données validées manquantes pour {missing}.",
            "series": series,
            "chart_choice_needed": False,
        }

    chart_type = chart_details.get("chart_type")
    colors = chart_details.get("colors") or []
    per_value_colors = chart_type in {"bar", "bar_horizontal", "pie"}
    colors_complete = bool(colors) and (
        not per_value_colors or len(colors) == 1 or len(colors) >= len(series["values"])
    )
    if not chart_type or not colors_complete:
        return {
            "answer": (
                f"{answer}\n\n{_chart_table(series)}\n\n"
                "Choisissez le type de graphique et une couleur pour chaque année."
            ),
            "series": series,
            "chart_choice_needed": True,
        }
    if chart_type == "pie" and any(value < 0 for value in series["values"]):
        return {
            "answer": f"{answer}\n\n{_chart_table(series)}\n\nUn camembert ne peut pas représenter cette série car elle contient une valeur négative.",
            "series": series,
            "chart_choice_needed": False,
        }

    rendered = t.chart_tool(
        chart_type=chart_type,
        labels=series["labels"],
        values=series["values"],
        title=series["title"],
        ylabel=series["ylabel"],
        color=chart_details.get("color"),
        colors=colors if len(colors) > 1 else None,
    )
    if rendered.get("error"):
        return {
            "answer": f"{answer}\n\nImpossible de générer le graphique : {rendered['error']}",
            "series": series,
            "chart_choice_needed": False,
        }
    return {
        "answer": f"{answer}\n\n**Visualisation**\n\n![Graphique]({rendered['path']})",
        "series": series,
        "chart_choice_needed": False,
        "tool": {"name": "chart_tool", "args": {**chart_details, **series}},
    }


def run_multihop_workflow(question):
    """Plan, execute independent evidence hops concurrently, then synthesize once."""
    started = time.perf_counter()
    try:
        plan_started = time.perf_counter()
        llm_trace = []
        plan = build_multihop_plan(question, llm_trace=llm_trace)
        plan_elapsed = round(time.perf_counter() - plan_started, 3)
    except (
        requests.RequestException,
        LLMProviderError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return None
    if not plan:
        return None

    execute_started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(plan["steps"]))) as pool:
        futures = {pool.submit(_execute_step, step): step for step in plan["steps"]}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                step = futures[future]
                results.append({
                    "step": step,
                    "evidence": [f"Étape indisponible : {type(exc).__name__}"],
                    "sources": [],
                    "tool": {"name": step["kind"], "args": step},
                    "elapsed": 0,
                })
    order = {step["id"]: index for index, step in enumerate(plan["steps"])}
    results.sort(key=lambda result: order[result["step"]["id"]])
    execute_elapsed = round(time.perf_counter() - execute_started, 3)

    evidence_started = time.perf_counter()
    evidence_pack = build_evidence_pack(results)
    evidence_elapsed = round(time.perf_counter() - evidence_started, 3)
    synthesis_started = time.perf_counter()
    answer = _synthesize(question, results, evidence_pack, llm_trace=llm_trace)
    synthesis_elapsed = round(time.perf_counter() - synthesis_started, 3)
    chart_started = time.perf_counter()
    chart_result = _apply_chart(
        question, answer, results, plan.get("chart"), evidence_pack=evidence_pack
    )
    chart_elapsed = round(time.perf_counter() - chart_started, 3)
    sources = response_sources(evidence_pack)
    tools = [{"name": "multi_hop_planner", "args": {"objective": plan["objective"]}}]
    tools.extend(result["tool"] for result in results)
    if chart_result.get("tool"):
        tools.append(chart_result["tool"])
    return {
        "answer": chart_result["answer"],
        "sources": sources,
        "tools": tools,
        "series": chart_result.get("series"),
        "chart_choice_needed": chart_result.get("chart_choice_needed", False),
        "workflow": {
            "type": "multi_hop",
            "plan": plan,
            "evidence_pack": evidence_pack,
            "timings": {
                "planning": plan_elapsed,
                "parallel_execution": execute_elapsed,
                "evidence_builder": evidence_elapsed,
                "synthesis": synthesis_elapsed,
                "chart": chart_elapsed,
                "total": round(time.perf_counter() - started, 3),
                "individual_steps": {
                    result["step"]["id"]: result["elapsed"] for result in results
                },
            },
            "llm_calls": llm_trace,
        },
    }
