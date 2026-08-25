"""Verify forward-looking management outlook against later published results.

The engine consumes the shared Evidence Pack after retrieval and verification.
It keeps the original outlook, subsequent financial facts and later management
explanations separate so a language model cannot silently turn an aspiration
into a measured target or compare it with an unrelated KPI.
"""

from __future__ import annotations

import json
import re
from typing import Any

from documents.services.agent.llm_gateway import LLMProviderError, chat
from documents.services.agent.prompt_registry import render_prompt


_OUTLOOK_RE = re.compile(
    r"perspectives?|outlook|guidance|objectifs?|ambitions?|attentes?|engagements?|"
    r"pr[ée]visions?|anticipe|pr[ée]voit|vise|devrait|compte (?:atteindre|poursuivre)",
    re.I,
)
_VERIFICATION_RE = re.compile(
    r"atteint|r[ée]alis[ée]|concr[ée]tis[ée]|respect[ée]|tenu|tenue|confirm[ée]|"
    r"non atteint|partiellement|confronte|compare|v[ée]rifie|[ée]cart|"
    r"r[ée]sultats? (?:obtenus?|effectifs?|publi[ée]s?)|s.est mat[ée]rialis",
    re.I,
)
_LATER_RE = re.compile(
    r"rapports? suivants?|publications? suivantes?|exercices? suivants?|"
    r"ann[ée]es? suivantes?|ult[ée]rieurs?|par la suite",
    re.I,
)
_SIMPLE_LOOKUP_RE = re.compile(
    r"^\s*(?:quelles?|donne|r[ée]sume|explique).{0,35}(?:perspectives?|objectifs?|guidance)",
    re.I,
)
_BUDGET_RE = re.compile(r"budget|forecast\s*(?:vs|versus)|budget\s*(?:vs|versus)", re.I)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_RANGE_RE = re.compile(
    r"(?:entre|de|du)\s*((?:19|20)\d{2})\s*(?:et|[àa]|au|[-–])\s*"
    r"((?:19|20)\d{2})",
    re.I,
)
_FORWARD_STATEMENT_RE = re.compile(
    r"perspectives?|outlook|guidance|objectif|ambition|attend|anticipe|pr[ée]voit|"
    r"vise|entend|devrait|compte (?:atteindre|poursuivre)|s.engage|table sur",
    re.I,
)
_MEASURABLE_TARGET_RE = re.compile(
    r"(?:atteindre|viser?|objectif|guidance|attend|pr[ée]voit|perspectives?).{0,80}"
    r"(?:\d+[,.]?\d*\s*(?:%|m\b|md\b|mm(?:ad|dh)\b|m(?:ad|dh)\b|millions?|milliards?|x\b))|"
    r"(?:\d+[,.]?\d*\s*(?:%|m\b|md\b|mm(?:ad|dh)\b|m(?:ad|dh)\b|millions?|milliards?|x\b))"
    r".{0,80}(?:objectif|guidance|atteindre|viser?|perspectives?)",
    re.I,
)
_METRIC_PATTERNS = {
    "revenue": re.compile(r"chiffre d.affaires|revenus?|ventes?|croissance de l.activit[ée]", re.I),
    "net_income": re.compile(r"r[ée]sultat net|b[ée]n[ée]fice net", re.I),
    "ebitda": re.compile(r"\bebitda\b", re.I),
    "ebit": re.compile(r"\bebit\b|r[ée]sultat (?:d.exploitation|op[ée]rationnel)", re.I),
    "operating_margin": re.compile(r"marge (?:op[ée]rationnelle|d.exploitation)", re.I),
    "net_margin": re.compile(r"marge nette", re.I),
    "ebitda_margin": re.compile(r"marge (?:d.)?ebitda", re.I),
    "roe": re.compile(r"\broe\b|rentabilit[ée] des capitaux propres", re.I),
    "roa": re.compile(r"\broa\b|rentabilit[ée] des actifs", re.I),
    "cash_flow": re.compile(r"cash.?flow|flux de tr[ée]sorerie", re.I),
    "net_debt": re.compile(r"dette nette|endettement net", re.I),
}
_ALLOWED_STATUSES = {
    "attained", "partially_attained", "not_attained", "not_measurable", "insufficient",
}
_STATUS_LABELS = {
    "attained": "Objectif atteint",
    "partially_attained": "Objectif partiellement atteint",
    "not_attained": "Objectif non atteint",
    "not_measurable": "Perspective non mesurable",
    "insufficient": "Preuves insuffisantes",
}
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
DEFAULT_OUTLOOK_METRICS = ("revenue", "net_income", "operating_margin", "roe")


def _years(question: str) -> list[int]:
    years = {int(year) for year in _YEAR_RE.findall(question or "")}
    match = _RANGE_RE.search(question or "")
    if match:
        start, end = sorted(map(int, match.groups()))
        if end - start <= 20:
            years.update(range(start, end + 1))
    return sorted(years)


def outlook_verification_intent(question: str) -> dict[str, Any]:
    """Return a conservative routing decision for outlook-to-outcome checks."""
    normalized = " ".join((question or "").split())
    years = _years(normalized)
    has_outlook = bool(_OUTLOOK_RE.search(normalized))
    has_verification = bool(_VERIFICATION_RE.search(normalized))
    temporal_scope = len(years) >= 2 or bool(_LATER_RE.search(normalized))
    simple_lookup = bool(_SIMPLE_LOOKUP_RE.search(normalized)) and not has_verification
    budget_request = bool(_BUDGET_RE.search(normalized))
    required = (
        has_outlook and has_verification and temporal_scope
        and not simple_lookup and not budget_request
    )
    return {
        "required": required,
        "years": years,
        "announcement_year": min(years) if years else None,
        "outcome_years": years[1:] if len(years) >= 2 else [],
        "score": sum((has_outlook, has_verification, temporal_scope)),
        "reasons": [
            reason for reason, present in (
                ("forward_looking_subject", has_outlook),
                ("outcome_verification", has_verification),
                ("later_period_scope", temporal_scope),
                ("simple_outlook_lookup", simple_lookup),
                ("budget_comparison", budget_request),
            ) if present
        ],
    }


def should_verify_outlook(question: str) -> bool:
    return bool(outlook_verification_intent(question)["required"])


def has_outlook_subject(question: str) -> bool:
    """Return whether a query asks about outlook, even without verification."""
    return bool(_OUTLOOK_RE.search(" ".join((question or "").split())))


def outlook_plan_steps(
    question: str,
    metrics: list[str] | None = None,
    *,
    max_steps: int = 6,
) -> list[dict[str, Any]]:
    """Build balanced announcement, outcome and KPI hops for parallel execution."""
    intent = outlook_verification_intent(question)
    announcement_year = intent["announcement_year"]
    outcome_years = intent["outcome_years"]
    selected_metrics = list(dict.fromkeys(metrics or DEFAULT_OUTLOOK_METRICS))
    documentary = [
        {
            "id": "outlook_announcement",
            "kind": "document_search",
            "query": f"Perspectives objectifs guidance ambitions annoncés. {question}",
            "years": [announcement_year] if announcement_year else [],
        },
        {
            "id": "outlook_outcomes",
            "kind": "document_search",
            "query": f"Résultats obtenus atteinte des objectifs explication des écarts. {question}",
            "years": outcome_years,
        },
    ]
    financial = [
        {
            "id": f"outlook_financial_{metric}",
            "kind": "financial_series",
            "metric": metric,
            "years": outcome_years,
        }
        for metric in selected_metrics
    ]
    return (documentary + financial)[:max_steps]


def _publication_year(source: dict[str, Any]) -> int | None:
    value = source.get("publication_year")
    if isinstance(value, int):
        return value
    match = _YEAR_RE.search(str(source.get("document") or ""))
    return int(match.group()) if match else None


def _reference(source: dict[str, Any]) -> str | None:
    document = source.get("document") or source.get("source")
    if not document:
        return None
    return f"{document}, page {source['page']}" if source.get("page") else str(document)


def _metrics(text: str) -> set[str]:
    return {name for name, pattern in _METRIC_PATTERNS.items() if pattern.search(text or "")}


def _scope_hint(text: str) -> str | None:
    """Extract only explicit scopes; an unknown scope must not be invented."""
    normalized = text or ""
    if re.search(
        r"\bcr2\b.{0,300}(?:perspectives?|objectif|pr[ée]voit|vise).{0,100}\d|"
        r"(?:perspectives?|objectif|pr[ée]voit|vise).{0,100}\d.{0,300}\bcr2\b",
        normalized,
        re.I,
    ):
        return "cr2"
    if re.search(r"\bpowercard\b", normalized, re.I):
        return "powercard"
    if re.search(r"\bcr2\b", normalized, re.I) and re.search(
        r"\b(?:groupe|consolid[ée]e?s?)\b", normalized, re.I
    ):
        return None
    if re.search(r"\b(?:groupe|consolid[ée]e?s?)\b", normalized, re.I):
        return "consolidated"
    return None


def _normalized_scope(value: Any) -> str | None:
    normalized = " ".join(str(value or "").lower().split())
    aliases = {
        "group": "consolidated",
        "groupe": "consolidated",
        "consolidé": "consolidated",
        "consolide": "consolidated",
    }
    return aliases.get(normalized, normalized or None)


def build_outlook_verification_brief(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a chronology-aware brief without mixing announcements and outcomes."""
    intent = outlook_verification_intent(question)
    announcement_year = intent["announcement_year"]
    outlooks = []
    later_explanations = []
    for item in evidence_pack.get("qualitative_evidence") or []:
        text = " ".join(str(item.get("text") or "").split())
        sources = []
        for source in item.get("sources") or []:
            if source.get("evidence_status") == "rejected":
                continue
            sources.append({
                "reference": _reference(source),
                "publication_year": _publication_year(source),
                "quote": source.get("quote") or text,
                "status": source.get("evidence_status"),
            })
        if not text or not sources:
            continue
        years = {source["publication_year"] for source in sources if source["publication_year"]}
        record = {
            "id": item.get("id"),
            "subject": item.get("subject"),
            "text": text,
            "metrics": sorted(_metrics(text)),
            "scope": _scope_hint(text),
            "sources": sources,
        }
        if _FORWARD_STATEMENT_RE.search(text) and (
            announcement_year is None or announcement_year in years
        ):
            record["measurable_target"] = bool(_MEASURABLE_TARGET_RE.search(text))
            outlooks.append(record)
        if announcement_year is not None and any(year > announcement_year for year in years):
            later_explanations.append(record)

    facts = []
    for fact in evidence_pack.get("facts") or []:
        year = fact.get("fiscal_year")
        if not fact.get("usable") or year is None:
            continue
        if announcement_year is not None and int(year) <= announcement_year:
            continue
        facts.append({
            "id": fact.get("id"),
            "subject": fact.get("subject"),
            "fiscal_year": int(year),
            "scope": fact.get("scope"),
            "value": fact.get("value"),
            "unit": fact.get("unit"),
            "currency": fact.get("currency"),
            "sources": [
                {
                    "reference": _reference(source),
                    "quote": source.get("quote") or "",
                    "status": source.get("evidence_status"),
                }
                for source in fact.get("sources") or []
                if source.get("evidence_status") != "rejected"
            ],
        })
    return {
        "version": "1.0",
        "question": " ".join((question or "").split()),
        "routing": intent,
        "outlook_statements": outlooks,
        "subsequent_financial_facts": facts,
        "later_management_explanations": later_explanations,
        "evidence_status": (verification or {}).get("status"),
        "missing_requirements": (verification or {}).get("missing_requirements") or {},
    }


def _parse_json(content: str) -> dict[str, Any]:
    return json.loads(_JSON_FENCE_RE.sub("", (content or "").strip()))


def _validated_result(raw: dict[str, Any], brief: dict[str, Any]) -> dict[str, Any]:
    outlooks = {item["id"]: item for item in brief["outlook_statements"] if item.get("id")}
    facts = {item["id"]: item for item in brief["subsequent_financial_facts"] if item.get("id")}
    explanations = {
        item["id"]: item for item in brief["later_management_explanations"] if item.get("id")
    }
    assessments = []
    for candidate in raw.get("assessments") or []:
        outlook = outlooks.get(candidate.get("outlook_evidence_id"))
        fact_ids = [
            item for item in dict.fromkeys(candidate.get("result_fact_ids") or []) if item in facts
        ]
        explanation_ids = [
            item for item in dict.fromkeys(candidate.get("explanation_evidence_ids") or [])
            if item in explanations
        ]
        status = candidate.get("status")
        if status not in _ALLOWED_STATUSES:
            status = "insufficient"
        outlook_metrics = set((outlook or {}).get("metrics") or [])
        outlook_scope = _normalized_scope((outlook or {}).get("scope"))
        comparable_fact_ids = [
            fact_id for fact_id in fact_ids
            if facts[fact_id].get("subject") in outlook_metrics
            and (
                outlook_scope is None
                or _normalized_scope(facts[fact_id].get("scope")) == outlook_scope
            )
        ]
        if outlook is None:
            status = "insufficient"
        elif not outlook.get("measurable_target"):
            status = "not_measurable"
        elif not comparable_fact_ids:
            status = "insufficient"
        fact_ids = comparable_fact_ids
        explanation = " ".join(str(candidate.get("explanation") or "").split())
        if status == "not_measurable":
            fact_ids = []
            explanation = (
                "La perspective est qualitative ou ne contient pas de seuil et de "
                "périmètre permettant de mesurer objectivement son atteinte."
            )
        elif status == "insufficient":
            fact_ids = []
            explanation = (
                "Une perspective traçable a été retrouvée, mais aucune donnée "
                "ultérieure du même KPI et du même périmètre ne permet de la "
                "confronter de manière fiable."
            )
        try:
            confidence = max(0.0, min(float(candidate.get("confidence", 0)), 1.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if status == "insufficient":
            confidence = min(confidence, 0.49)
        elif status == "not_measurable":
            confidence = min(confidence, 0.65)
        assessments.append({
            "outlook_evidence_id": (outlook or {}).get("id"),
            "outlook": (outlook or {}).get("text") or "Perspective non identifiée",
            "status": status,
            "result_fact_ids": fact_ids,
            "explanation_evidence_ids": explanation_ids,
            "explanation": explanation,
            "confidence": round(confidence, 2),
            "outlook_evidence": outlook,
            "result_facts": [facts[item] for item in fact_ids],
            "later_explanations": [explanations[item] for item in explanation_ids],
        })
    if not assessments:
        assessments = [{
            "outlook_evidence_id": None,
            "outlook": "Aucune perspective mesurable et traçable n'a été isolée.",
            "status": "insufficient",
            "result_fact_ids": [],
            "explanation_evidence_ids": [],
            "explanation": "Les preuves disponibles ne permettent pas une vérification chronologique fiable.",
            "confidence": 0.0,
            "outlook_evidence": None,
            "result_facts": [],
            "later_explanations": [],
        }]
    statuses = {item["status"] for item in assessments}
    overall = next(iter(statuses)) if len(statuses) == 1 else "mixed"
    return {"status": "complete", "overall_status": overall, "assessments": assessments}


def _render_answer(result: dict[str, Any]) -> str:
    lines = ["**Vérification des perspectives annoncées**", ""]
    for index, assessment in enumerate(result.get("assessments") or [], start=1):
        lines.append(f"**Perspective {index} — {_STATUS_LABELS[assessment['status']]}**")
        outlook = assessment["outlook"]
        if len(outlook) > 420:
            shortened = outlook[:420].rsplit(" ", 1)[0].rstrip(" ,;:")
            outlook = f"{shortened}..."
        lines.append(f"Perspective analysée : {outlook}")
        if assessment.get("explanation"):
            lines.append(assessment["explanation"])
        references = []
        outlook = assessment.get("outlook_evidence") or {}
        references.extend(
            source["reference"] for source in outlook.get("sources") or [] if source.get("reference")
        )
        for fact in assessment.get("result_facts") or []:
            references.extend(
                source["reference"] for source in fact.get("sources") or [] if source.get("reference")
            )
        for evidence in assessment.get("later_explanations") or []:
            references.extend(
                source["reference"] for source in evidence.get("sources") or [] if source.get("reference")
            )
        if references:
            lines.append("Preuves : " + "; ".join(f"**{item}**" for item in dict.fromkeys(references)) + ".")
        lines.append(f"Confiance : {round(assessment['confidence'] * 100)} %.")
        lines.append("")
    lines.append(
        "Le verdict porte uniquement sur les objectifs mesurables et les résultats ultérieurs "
        "retrouvés. Une ambition qualitative sans seuil vérifiable n'est pas déclarée atteinte."
    )
    return "\n".join(lines)


def generate_outlook_verification(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
    *,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Confront outlook evidence with chronologically later financial facts."""
    brief = build_outlook_verification_brief(question, evidence_pack, verification)
    fallback = _validated_result({}, brief)
    if not brief["outlook_statements"] or not brief["subsequent_financial_facts"]:
        fallback.update({"brief": brief, "mode": "deterministic_insufficient"})
        fallback["answer"] = _render_answer(fallback)
        return fallback
    prompt = render_prompt(
        "outlook_verification",
        OUTLOOK_BRIEF=json.dumps(brief, ensure_ascii=False),
    )
    try:
        call = chat(
            [{"role": "user", "content": prompt}],
            purpose="outlook_verification",
            max_tokens=1100,
            temperature=0,
            json_mode=True,
        )
        if llm_trace is not None:
            llm_trace.append(call.trace())
        result = _validated_result(_parse_json(call.content), brief)
        result.update({"brief": brief, "mode": "llm_structured"})
    except (LLMProviderError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        result = fallback
        result.update({"brief": brief, "mode": "deterministic_fallback"})
    result["answer"] = _render_answer(result)
    return result
