"""Compare management narratives across successive financial publications.

The engine is deliberately downstream from retrieval and evidence verification.
It does not search documents itself and does not calculate financial values. It
compares traceable qualitative passages already present in the shared Evidence
Pack, then validates every evidence identifier returned by the language model.
"""

from __future__ import annotations

import json
import re
from typing import Any

from documents.services.agent.llm_gateway import LLMProviderError, chat
from documents.services.agent.prompt_registry import render_prompt


_NARRATIVE_RE = re.compile(
    r"discours|narrati(?:f|ve)|communication|commentaires?|explications?|"
    r"justifications?|message|position|raison|management|direction|"
    r"th[èe]mes?|risques?|strat[ée]gie|perspectives?",
    re.I,
)
_TEMPORAL_RE = re.compile(
    r"[ée]volu|chang|coh[ée]ren|incoh[ée]ren|stable|stabilit[ée]|"
    r"d.un rapport [àa] l.autre|rapports? successifs?|entre (?:les )?rapports?|"
    r"appar(?:a[iî]t|ition)|dispar(?:a[iî]t|ition)|nouve(?:au|lle)|"
    r"contredi|diff[èe]re|reste le m[êe]me|m[êe]me discours|compare",
    re.I,
)
_REPORT_RE = re.compile(r"rapports?|publications?|annuels?|semestriels?", re.I)
_SIMPLE_LOOKUP_RE = re.compile(
    r"^\s*(?:que|qu.est.ce que)\s+(?:dit|indique|mentionne)\s+le rapport",
    re.I,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_RANGE_RE = re.compile(
    r"(?:entre|de|du)\s*((?:19|20)\d{2})\s*(?:et|[àa]|au|[-–])\s*"
    r"((?:19|20)\d{2})",
    re.I,
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
_ALLOWED_STATUSES = {
    "stable", "evolved", "new", "disappeared", "contradictory", "insufficient",
}
_STATUS_LABELS = {
    "stable": "Discours stable",
    "evolved": "Discours en évolution",
    "new": "Nouveau thème retrouvé",
    "disappeared": "Thème non retrouvé ensuite",
    "contradictory": "Contradiction narrative possible",
    "insufficient": "Preuves insuffisantes",
}


def _years(question: str) -> list[int]:
    match = _RANGE_RE.search(question or "")
    if match:
        start, end = sorted(map(int, match.groups()))
        if end - start <= 20:
            return list(range(start, end + 1))
    return list(dict.fromkeys(int(year) for year in _YEAR_RE.findall(question or "")))


def narrative_consistency_intent(question: str) -> dict[str, Any]:
    """Return a conservative and auditable routing decision."""
    normalized = " ".join((question or "").split())
    years = _years(normalized)
    has_narrative = bool(_NARRATIVE_RE.search(normalized))
    has_temporal = bool(_TEMPORAL_RE.search(normalized))
    has_reports = bool(_REPORT_RE.search(normalized))
    simple_lookup = bool(_SIMPLE_LOOKUP_RE.search(normalized)) and len(years) <= 1
    temporal_scope = len(years) >= 2 or has_reports
    required = has_narrative and has_temporal and temporal_scope and not simple_lookup
    return {
        "required": required,
        "years": years,
        "score": sum((has_narrative, has_temporal, temporal_scope)),
        "reasons": [
            reason for reason, present in (
                ("narrative_subject", has_narrative),
                ("temporal_comparison", has_temporal),
                ("multi_publication_scope", temporal_scope),
                ("simple_document_lookup", simple_lookup),
            ) if present
        ],
    }


def should_compare_narratives(question: str) -> bool:
    return bool(narrative_consistency_intent(question)["required"])


def narrative_search_steps(question: str, *, max_steps: int = 6) -> list[dict[str, Any]]:
    """Build one independent documentary hop per explicit publication year."""
    years = _years(question)
    if years:
        years = years[-max_steps:]
        return [
            {
                "id": f"narrative_document_{year}",
                "kind": "document_search",
                "query": question,
                "years": [year],
            }
            for year in years
        ]
    return [{
        "id": "narrative_document_1",
        "kind": "document_search",
        "query": question,
        "years": [],
    }]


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
    page = source.get("page")
    return f"{document}, page {page}" if page else str(document)


def build_narrative_consistency_brief(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact text-only brief with publication-aware evidence."""
    passages = []
    covered_years = set()
    for item in evidence_pack.get("qualitative_evidence") or []:
        text = " ".join(str(item.get("text") or "").split())
        if not text:
            continue
        sources = []
        for source in item.get("sources") or []:
            if source.get("evidence_status") == "rejected":
                continue
            year = _publication_year(source)
            if year:
                covered_years.add(year)
            sources.append({
                "reference": _reference(source),
                "publication_year": year,
                "quote": source.get("quote") or text,
                "status": source.get("evidence_status"),
            })
        if sources:
            passages.append({
                "id": item.get("id"),
                "domain": item.get("domain"),
                "subject": item.get("subject"),
                "text": text,
                "sources": sources,
            })
    requested_years = _years(question)
    complete_coverage = bool(requested_years) and set(requested_years).issubset(covered_years)
    return {
        "version": "1.0",
        "question": " ".join((question or "").split()),
        "routing": narrative_consistency_intent(question),
        "requested_publication_years": requested_years,
        "covered_publication_years": sorted(covered_years),
        "complete_publication_coverage": complete_coverage,
        "qualitative_passages": passages,
        "evidence_status": (verification or {}).get("status"),
        "missing_requirements": (verification or {}).get("missing_requirements") or {},
    }


def _parse_json(content: str) -> dict[str, Any]:
    return json.loads(_JSON_FENCE_RE.sub("", (content or "").strip()))


def _validated_result(raw: dict[str, Any], brief: dict[str, Any]) -> dict[str, Any]:
    known = {
        item["id"]: item for item in brief.get("qualitative_passages") or []
        if item.get("id")
    }
    comparisons = []
    for candidate in raw.get("comparisons") or []:
        evidence_ids = list(dict.fromkeys(candidate.get("evidence_ids") or []))
        evidence_ids = [item for item in evidence_ids if item in known]
        evidence_years = {
            source.get("publication_year")
            for evidence_id in evidence_ids
            for source in known[evidence_id].get("sources") or []
            if source.get("publication_year")
        }
        status = candidate.get("status")
        if status not in _ALLOWED_STATUSES:
            status = "insufficient"
        if status in {"stable", "evolved", "contradictory"} and len(evidence_years) < 2:
            status = "insufficient"
        if status in {"new", "disappeared"} and not brief.get("complete_publication_coverage"):
            status = "insufficient"
        if not evidence_ids:
            status = "insufficient"
        try:
            confidence = max(0.0, min(float(candidate.get("confidence", 0)), 1.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if status == "insufficient":
            confidence = min(confidence, 0.49)
        if status in {"new", "disappeared"}:
            confidence = min(confidence, 0.7)
        comparisons.append({
            "theme": " ".join(str(candidate.get("theme") or "Thème non identifié").split()),
            "status": status,
            "evidence_ids": evidence_ids,
            "summary": " ".join(str(candidate.get("summary") or "").split()),
            "confidence": round(confidence, 2),
            "evidence": [known[item] for item in evidence_ids],
        })
    if not comparisons:
        comparisons = [{
            "theme": "Thème demandé",
            "status": "insufficient",
            "evidence_ids": [],
            "summary": (
                "Les passages traçables disponibles ne couvrent pas au moins deux "
                "publications comparables."
            ),
            "confidence": 0.0,
            "evidence": [],
        }]
    overall = "mixed" if len({item["status"] for item in comparisons}) > 1 else comparisons[0]["status"]
    return {"status": "complete", "overall_status": overall, "comparisons": comparisons}


def _render_answer(result: dict[str, Any], brief: dict[str, Any]) -> str:
    lines = ["**Analyse de cohérence narrative**", ""]
    for comparison in result.get("comparisons") or []:
        label = _STATUS_LABELS.get(comparison["status"], "Analyse narrative")
        lines.append(f"**{comparison['theme']} — {label}**")
        lines.append(comparison.get("summary") or "Aucune conclusion fiable n'est disponible.")
        references = list(dict.fromkeys(
            source["reference"]
            for evidence in comparison.get("evidence") or []
            for source in evidence.get("sources") or []
            if source.get("reference")
        ))
        if references:
            lines.append("Passages comparés : " + "; ".join(f"**{item}**" for item in references) + ".")
        lines.append(f"Confiance : {round(comparison['confidence'] * 100)} %.")
        lines.append("")
    missing = sorted(
        set(brief.get("requested_publication_years") or [])
        - set(brief.get("covered_publication_years") or [])
    )
    if missing:
        lines.append(
            "Couverture incomplète : aucun passage suffisamment traçable n'a été "
            f"retrouvé pour {', '.join(map(str, missing))}."
        )
    lines.append(
        "Une absence signifie « non retrouvé dans les sources analysées » et non que "
        "le sujet est nécessairement absent de tous les documents."
    )
    return "\n".join(lines)


def generate_narrative_consistency(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
    *,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare retrieved narratives and validate every cited evidence id."""
    brief = build_narrative_consistency_brief(question, evidence_pack, verification)
    fallback = _validated_result({}, brief)
    distinct_years = set(brief.get("covered_publication_years") or [])
    if len(distinct_years) < 2 or not brief["qualitative_passages"]:
        fallback.update({"brief": brief, "mode": "deterministic_insufficient"})
        fallback["answer"] = _render_answer(fallback, brief)
        return fallback
    prompt = render_prompt(
        "narrative_consistency",
        NARRATIVE_BRIEF=json.dumps(brief, ensure_ascii=False),
    )
    try:
        call = chat(
            [{"role": "user", "content": prompt}],
            purpose="narrative_consistency",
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
    result["answer"] = _render_answer(result, brief)
    return result
