"""Evidence-bound executive summary generation.

The engine is a restitution layer: it consumes only outputs already validated
by the StateGraph and never performs retrieval, calculations, or tool calls.
"""

from __future__ import annotations

import json
import re
from typing import Any

from documents.services.agent.financial_commentary import (
    _commentary_grounding_issues,
)
from documents.services.agent.llm_gateway import LLMProviderError, chat
from documents.services.agent.prompt_registry import render_prompt


_EXECUTIVE_REQUEST_RE = re.compile(
    r"\b(?:executive\s+summary|r[ée]sum[ée]\s+ex[ée]cutif|synth[èe]se\s+ex[ée]cutive|"
    r"comit[ée]\s+(?:de\s+)?direction|comex|premi[èe]re\s+page\s+(?:du\s+)?rapport|"
    r"note\s+de\s+synth[èe]se|vue\s+d['’]ensemble\s+(?:pour\s+)?(?:la\s+)?direction)\b",
    re.I,
)
_QUALITATIVE_CLAIM_RE = re.compile(
    r"\b(?:risqu\w*|strat[ée]g\w*|accelr8|backlog|international\w*|"
    r"acquisition\w*|cybers[ée]curit\w*|gouvernance|esg|rse)\b",
    re.I,
)
_UNSUPPORTED_ACTION_RE = re.compile(
    r"\b(?:doit|devrait|n[ée]cessite|requiert|recommand\w*|surveill\w*|"
    r"vigilance|pr[ée]occup\w*|attention particuli[èe]re|pour assurer|"
    r"afin d['’]assurer)\b",
    re.I,
)
_REFERENCE_RE = re.compile(
    r"\b(?:Rapport|Pr[ée]sentation|Communiqu[ée]|Document|Formulaire)\b"
    r"[^\n;\]]{0,90}?(?:,\s*)?(?:p\.?|page)\s*\d+",
    re.I,
)


def should_generate_executive_summary(question: str) -> bool:
    """Keep simple and ordinary analytical requests on the faster path."""
    return bool(_EXECUTIVE_REQUEST_RE.search(question or ""))


def build_executive_summary_brief(
    question: str,
    commentary: dict[str, Any],
    verification: dict[str, Any] | None = None,
    comparative_analysis: dict[str, Any] | None = None,
    evidence_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select a compact, auditable subset of already validated outputs."""
    source_brief = commentary.get("brief") or {}
    comparative = source_brief.get("comparative_analysis") or comparative_analysis or {}
    metrics = list(comparative.get("metrics") or [])
    priority = {
        "revenue": 0,
        "operating_margin": 1,
        "ebitda_margin": 2,
        "net_income": 3,
        "roe": 4,
        "cash_flow": 5,
        "net_debt": 6,
    }
    metrics.sort(key=lambda item: priority.get(item.get("metric"), 99))

    verified_facts = list(source_brief.get("verified_facts") or [])
    latest_by_metric = {}
    for fact in verified_facts:
        metric = fact.get("subject")
        current = latest_by_metric.get(metric)
        if current is None or (fact.get("fiscal_year") or 0) > (current.get("fiscal_year") or 0):
            latest_by_metric[metric] = fact

    evidence_pack = evidence_pack or {}
    qualitative_context = []
    for item in evidence_pack.get("qualitative_evidence") or []:
        sources = []
        for source in item.get("sources") or []:
            document = source.get("document") or source.get("source")
            page = source.get("page")
            if not document or page is None or not source.get("quote"):
                continue
            sources.append({
                "document_id": source.get("document_id"),
                "reference": f"{document}, page {page}",
                "quote": source.get("quote"),
                "status": source.get("evidence_status") or item.get("status"),
            })
        if sources:
            qualitative_context.append({
                "domain": item.get("domain"),
                "subject": item.get("subject"),
                "statement": item.get("text"),
                "sources": sources[:3],
            })

    missing = source_brief.get("missing_information") or {}
    verification = verification or source_brief.get("verification") or {}
    return {
        "version": "1.0",
        "objective": " ".join((question or "").split()),
        "validated_commentary": commentary.get("answer") or "",
        "key_metrics": metrics[:5],
        "latest_verified_facts": [
            latest_by_metric[key]
            for key in sorted(latest_by_metric, key=lambda key: priority.get(key, 99))
        ][:5],
        "documented_drivers": list(source_brief.get("documented_drivers") or [])[:4],
        "documentary_context": (
            list(source_brief.get("documentary_context") or []) + qualitative_context
        )[:6],
        "external_evidence": list(source_brief.get("external_evidence") or [])[:2],
        "conflicts": list(source_brief.get("conflicts") or [])[:3],
        "missing_information": missing,
        "limitations": list(comparative.get("limitations") or [])[:4],
        "verification": {
            "status": verification.get("status"),
            "coverage": verification.get("coverage"),
            "confidence": verification.get("confidence"),
        },
    }


def deterministic_executive_summary(
    commentary: dict[str, Any],
    brief: dict[str, Any],
) -> str:
    """Safe fallback that shortens the validated commentary without new facts."""
    metrics = brief.get("key_metrics") or []
    if not metrics:
        source = (commentary.get("answer") or "").strip()
        if source:
            return "**Synthèse exécutive**\n\n" + source
        return (
            "**Synthèse exécutive**\n\n"
            "Les preuves validées sont insuffisantes pour produire une synthèse décisionnelle."
        )

    overview = (
        "Les indicateurs validés présentent des trajectoires différenciées. "
        "La dynamique d'activité, le résultat et les ratios de rentabilité doivent "
        "être lus conjointement, sans déduire de causalité non documentée."
    )
    messages = []
    attention = []
    for metric in metrics[:5]:
        label = metric.get("label") or metric.get("metric") or "Indicateur"
        trend = metric.get("trend") or {}
        total = trend.get("total_change") or {}
        sentence = f"- **{label}** : tendance **{trend.get('direction', 'non déterminée')}**"
        if total.get("display_change"):
            sentence += f", évolution cumulée de **{total['display_change']}**"
        high = trend.get("high") or {}
        low = trend.get("low") or {}
        if high.get("display_value") and low.get("display_value"):
            sentence += (
                f"; point haut en {high.get('year')} ({high['display_value']}) et "
                f"point bas en {low.get('year')} ({low['display_value']})"
            )
        messages.append(sentence + ".")
        if trend.get("direction") == "volatile" or total.get("direction") == "baisse":
            attention.append(label)

    attention_lines = []
    if attention:
        attention_lines.append(
            "- La volatilité ou le recul observé concerne : " + ", ".join(attention) + "."
        )
    if brief.get("conflicts"):
        attention_lines.append("- Des contradictions restent signalées dans les preuves validées.")
    if any((brief.get("missing_information") or {}).values()):
        attention_lines.append("- Certaines informations demandées restent indisponibles.")
    if not brief.get("documented_drivers"):
        attention_lines.append(
            "- Les preuves disponibles n'établissent pas les causes des variations observées."
        )

    context_lines = []
    domain_labels = {
        "risk": "Risque documenté",
        "strategy": "Orientation stratégique",
        "acquisition": "Croissance externe",
        "esg": "Information ESG",
        "management_commentary": "Commentaire de gestion",
    }
    for item in (brief.get("documentary_context") or [])[:4]:
        statement = " ".join(str(item.get("statement") or "").split())
        statement = re.sub(
            r"^\[[^\]]+?(?:p\.?|page)\s*\d+\]\s*",
            "",
            statement,
            flags=re.I,
        )
        if not statement:
            continue
        if len(statement) > 360:
            complete = re.match(r"^(.{120,360}?[.!?])(?:\s|$)", statement)
            statement = (
                complete.group(1)
                if complete
                else statement[:357].rsplit(" ", 1)[0] + "..."
            )
        source = next(
            (
                source for source in item.get("sources") or []
                if source.get("reference")
            ),
            None,
        )
        if not source:
            continue
        label = domain_labels.get(item.get("domain"), "Contexte documentaire")
        context_lines.append(
            f"- **{label}** : {statement} **{source['reference']}**."
        )

    conclusion = (
        "La lecture consolidée met en évidence des performances contrastées. Les décisions "
        "doivent s'appuyer sur les tendances validées ci-dessus et conserver les limites "
        "documentaires signalées."
    )
    sections = [
        "**Synthèse exécutive**",
        overview,
        "**Messages clés**\n" + "\n".join(messages),
    ]
    if context_lines:
        sections.append("**Éléments documentaires**\n" + "\n".join(context_lines))
    sections.extend([
        "**Points d'attention**\n" + "\n".join(attention_lines),
        "**Conclusion décisionnelle**\n" + conclusion,
    ])
    return "\n\n".join(sections)


def _executive_grounding_issues(
    answer: str,
    commentary_brief: dict[str, Any],
    executive_brief: dict[str, Any],
) -> list[str]:
    """Apply the financial guard while allowing explicit absence statements."""
    issues = _commentary_grounding_issues(answer, commentary_brief)
    if "uncited_documented_claim" in issues and not executive_brief.get("documented_drivers"):
        documented_claims = re.findall(
            r"[^.!?]*(?:cause|facteur|explication)[^.!?]*document[^.!?]*[.!?]?",
            answer,
            flags=re.I,
        )
        if documented_claims and all(
            re.search(r"\b(?:ne|n['’]|aucun|absence|sans)\b", claim, re.I)
            for claim in documented_claims
        ):
            issues = [item for item in issues if item != "uncited_documented_claim"]
    for paragraph in re.split(r"\n\s*\n|\n(?=- )", answer or ""):
        if _QUALITATIVE_CLAIM_RE.search(paragraph) and not _REFERENCE_RE.search(paragraph):
            issues.append("uncited_qualitative_claim")
    if _UNSUPPORTED_ACTION_RE.search(answer or ""):
        issues.append("unsupported_recommendation")
    return issues


def generate_executive_summary(
    question: str,
    commentary: dict[str, Any],
    verification: dict[str, Any] | None = None,
    comparative_analysis: dict[str, Any] | None = None,
    evidence_pack: dict[str, Any] | None = None,
    *,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Produce a concise decision-oriented summary from validated outputs only."""
    brief = build_executive_summary_brief(
        question,
        commentary,
        verification,
        comparative_analysis,
        evidence_pack,
    )
    fallback = deterministic_executive_summary(commentary, brief)
    synthesis_inputs = (
        brief.get("documented_drivers")
        or brief.get("external_evidence")
        or brief.get("conflicts")
        or any((brief.get("missing_information") or {}).values())
        or brief.get("limitations")
    )
    if brief.get("key_metrics") and not synthesis_inputs:
        return {
            "answer": fallback,
            "brief": brief,
            "mode": (
                "deterministic_documentary_summary"
                if brief.get("documentary_context")
                else "deterministic_numeric_summary"
            ),
            "guard_issues": [],
        }
    prompt = render_prompt(
        "executive_summary",
        EXECUTIVE_BRIEF=json.dumps(brief, ensure_ascii=False),
    )
    try:
        call = chat(
            [{"role": "user", "content": prompt}],
            purpose="executive_summary",
            max_tokens=750,
            temperature=0,
        )
        if llm_trace is not None:
            llm_trace.append(call.trace())
        grounding_brief = dict(commentary.get("brief") or {})
        grounding_brief["documentary_context"] = list(
            grounding_brief.get("documentary_context") or []
        ) + list(brief.get("documentary_context") or [])
        issues = _executive_grounding_issues(call.content, grounding_brief, brief)
        if issues:
            return {
                "answer": fallback,
                "brief": brief,
                "mode": "deterministic_guard_fallback",
                "guard_issues": issues,
            }
        return {
            "answer": call.content.strip(),
            "brief": brief,
            "mode": "llm_grounded",
            "guard_issues": [],
        }
    except (LLMProviderError, KeyError, TypeError, ValueError):
        return {
            "answer": fallback,
            "brief": brief,
            "mode": "deterministic_provider_fallback",
            "guard_issues": [],
        }
