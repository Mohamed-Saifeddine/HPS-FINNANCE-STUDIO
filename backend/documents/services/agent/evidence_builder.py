"""Build a compact, auditable evidence pack from parallel tool results.

The builder is deliberately deterministic. Retrieval and extraction already
performed the expensive semantic work; this layer normalizes their outputs,
groups equivalent facts, preserves citations, and exposes real conflicts before
the synthesis model or chart renderer can consume them.
"""

from __future__ import annotations

import math
import json
import re
from collections import defaultdict
from typing import Any


RATIO_METRICS = {"roe", "roa", "operating_margin", "net_margin", "ebitda_margin"}
VALUE_RELATIVE_TOLERANCE = 0.0005
QUALITATIVE_SIMILARITY_THRESHOLD = 0.88

SOURCE_PRIORITY = {
    "annual_report": 100,
    "interim_report": 80,
    "quarterly_release": 70,
    "earnings_presentation": 60,
    "esg_report": 55,
    "proxy_form": 40,
    "market_data": 30,
    "unknown": 0,
}

EVIDENCE_STATUS_PRIORITY = {
    "rejected": 0,
    "candidate": 1,
    "partial": 2,
    "verified": 3,
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9À-ÿ]+")


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _tokens(value: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(value) if len(token) > 2}


def _similar_text(first: str, second: str) -> bool:
    first_tokens = _tokens(first)
    second_tokens = _tokens(second)
    if not first_tokens or not second_tokens:
        return _clean_text(first).lower() == _clean_text(second).lower()
    intersection = len(first_tokens & second_tokens)
    union = first_tokens | second_tokens
    jaccard = intersection / len(union)
    containment = intersection / min(len(first_tokens), len(second_tokens))
    return jaccard >= QUALITATIVE_SIMILARITY_THRESHOLD or containment >= 0.92


def _close_values(first: float, second: float) -> bool:
    return math.isclose(first, second, rel_tol=VALUE_RELATIVE_TOLERANCE, abs_tol=0.01)


def _source_type(item: dict[str, Any]) -> str:
    explicit = str(item.get("document_type") or item.get("source_type") or "").lower()
    if explicit in SOURCE_PRIORITY:
        return explicit
    label = str(item.get("source") or "").lower()
    if "annuel" in label or "annual" in label:
        return "annual_report"
    if "semestriel" in label or "interim" in label:
        return "interim_report"
    if "trimestriel" in label or "quarter" in label:
        return "quarterly_release"
    if "présentation" in label or "presentation" in label:
        return "earnings_presentation"
    if "esg" in label or "rse" in label:
        return "esg_report"
    return "unknown"


def _source(item: dict[str, Any], *, fallback_year: int | None = None) -> dict[str, Any]:
    source_type = _source_type(item)
    quote = _clean_text(item.get("quote") or item.get("text"))
    explicit_status = str(item.get("evidence_status") or "").lower()
    if explicit_status in EVIDENCE_STATUS_PRIORITY:
        evidence_status = explicit_status
    elif item.get("verified"):
        evidence_status = "verified"
    elif item.get("rank") is not None or quote:
        evidence_status = "candidate"
    else:
        evidence_status = "partial"
    return {
        "document_id": item.get("document_id"),
        "document": item.get("source") or item.get("document") or "Source non nommée",
        "document_type": source_type,
        "publication_year": item.get("publication_year") or item.get("document_year") or fallback_year,
        "page": item.get("page"),
        "quote": quote,
        "section": item.get("section"),
        "retrieval_rank": item.get("rank"),
        "verified": bool(item.get("verified")),
        "evidence_status": evidence_status,
        "used_in_answer": evidence_status in {"verified", "partial"},
        "candidate_for": item.get("candidate_for"),
        "candidate_year": item.get("candidate_year"),
        "candidate_reason": item.get("candidate_reason"),
        "extraction_method": item.get("extraction_method") or item.get("source_mode"),
        "confidence": item.get("confidence"),
        "metric_name": item.get("metric_name"),
        "priority": SOURCE_PRIORITY[source_type],
    }


def _source_key(source: dict[str, Any]) -> tuple[Any, ...]:
    return (
        source.get("document_id"),
        source.get("page"),
        source.get("quote", ""),
        source.get("document"),
    )


def _deduplicate_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique = {}
    for source in sources:
        key = _source_key(source)
        current = unique.get(key)
        if current is None or EVIDENCE_STATUS_PRIORITY.get(
            source.get("evidence_status"), 0
        ) > EVIDENCE_STATUS_PRIORITY.get(current.get("evidence_status"), 0):
            unique[key] = source
    return list(unique.values())


def _build_candidate_sources(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve retrieval references that did not become validated facts."""
    return _deduplicate_sources([
        _source(item, fallback_year=item.get("year"))
        for result in results
        for item in result.get("candidate_sources") or []
        if item.get("document_id") is not None or item.get("source")
    ])


def _fact_id(metric: str, year: int, scope: str, index: int) -> str:
    return f"{metric}:{year}:{scope}:{index}"


def _metric_candidate(result: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    metric = result["step"]["metric"]
    year = int(item["year"])
    is_ratio = metric in RATIO_METRICS
    return {
        "evidence_type": "kpi",
        "subject": metric,
        "fiscal_year": year,
        "period": item.get("period") or "annual",
        "scope": item.get("scope") or "unknown",
        "value": float(item["value"]),
        "unit": item.get("unit") or ("percent" if is_ratio else "MAD"),
        "currency": None if is_ratio else item.get("currency") or "MAD",
        "extraction_method": item.get("extraction_method") or item.get("source_mode") or "structured_store",
        "source": _source(item, fallback_year=year),
        "verified": bool(item.get("verified")),
    }


def _cluster_candidates(candidates: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    clusters: list[list[dict[str, Any]]] = []
    for candidate in candidates:
        matching = next(
            (
                cluster for cluster in clusters
                if _close_values(cluster[0]["value"], candidate["value"])
                and cluster[0]["unit"] == candidate["unit"]
                and cluster[0]["currency"] == candidate["currency"]
                and cluster[0]["period"] == candidate["period"]
            ),
            None,
        )
        if matching is None:
            clusters.append([candidate])
        else:
            matching.append(candidate)
    return clusters


def _fact_from_cluster(
    metric: str,
    year: int,
    scope: str,
    cluster: list[dict[str, Any]],
    index: int,
) -> dict[str, Any]:
    sources = _deduplicate_sources([candidate["source"] for candidate in cluster])
    representative = max(
        cluster,
        key=lambda candidate: (
            candidate["source"]["priority"],
            candidate["verified"],
            -abs(candidate["value"]),
        ),
    )
    corroborated = len(sources) > 1
    status = "corroborated" if corroborated else "verified" if representative["verified"] else "extracted"
    return {
        "id": _fact_id(metric, year, scope, index),
        "evidence_type": "kpi",
        "subject": metric,
        "fiscal_year": year,
        "period": representative["period"],
        "scope": scope,
        "value": representative["value"],
        "unit": representative["unit"],
        "currency": representative["currency"],
        "status": status,
        "usable": True,
        "extraction_methods": sorted({candidate["extraction_method"] for candidate in cluster}),
        "sources": sources,
        "confidence_signals": {
            "source_count": len(sources),
            "verified_source": any(source["verified"] for source in sources),
            "highest_source_priority": max((source["priority"] for source in sources), default=0),
        },
    }


def _resolve_conflict(facts: list[dict[str, Any]]) -> tuple[str | None, str]:
    ranked = sorted(
        facts,
        key=lambda fact: fact["confidence_signals"]["highest_source_priority"],
        reverse=True,
    )
    if len(ranked) < 2:
        return ranked[0]["id"], "single_candidate"
    highest = ranked[0]["confidence_signals"]["highest_source_priority"]
    second = ranked[1]["confidence_signals"]["highest_source_priority"]
    if highest > second:
        return ranked[0]["id"], "source_priority"
    return None, "manual_review_required"


def _build_financial_evidence(results: list[dict[str, Any]]):
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    requested: set[tuple[str, int]] = set()
    for result in results:
        step = result.get("step") or {}
        if step.get("kind") != "financial_series":
            continue
        metric = step.get("metric")
        requested.update((metric, int(year)) for year in step.get("years") or [])
        for item in result.get("series") or []:
            candidate = _metric_candidate(result, item)
            grouped[(metric, candidate["fiscal_year"], candidate["scope"])].append(candidate)

    facts = []
    conflicts = []
    for (metric, year, scope), candidates in sorted(grouped.items()):
        clusters = _cluster_candidates(candidates)
        cluster_facts = [
            _fact_from_cluster(metric, year, scope, cluster, index)
            for index, cluster in enumerate(clusters, start=1)
        ]
        if len(cluster_facts) > 1:
            selected_id, resolution = _resolve_conflict(cluster_facts)
            for fact in cluster_facts:
                fact["status"] = "selected_from_conflict" if fact["id"] == selected_id else "conflicting"
                fact["usable"] = fact["id"] == selected_id
            conflicts.append({
                "subject": metric,
                "fiscal_year": year,
                "scope": scope,
                "candidate_fact_ids": [fact["id"] for fact in cluster_facts],
                "selected_fact_id": selected_id,
                "resolution": resolution,
            })
        facts.extend(cluster_facts)

    found = {(fact["subject"], fact["fiscal_year"]) for fact in facts if fact["usable"]}
    missing = [
        {"subject": metric, "fiscal_year": year}
        for metric, year in sorted(requested - found)
    ]
    return facts, conflicts, missing


def _qualitative_domain(query: str) -> str:
    lowered = query.lower()
    if re.search(r"risqu|cyber|continuit", lowered):
        return "risk"
    if re.search(r"acquisition|fusion|croissance externe", lowered):
        return "acquisition"
    if re.search(r"\brse\b|\besg\b|durabilit", lowered):
        return "esg"
    if re.search(r"strat[ée]gi|international|expansion", lowered):
        return "strategy"
    return "management_commentary"


def _build_qualitative_evidence(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evidence = []
    for result in results:
        step = result.get("step") or {}
        if step.get("kind") != "document_search":
            continue
        query = _clean_text(step.get("query"))
        sources = result.get("sources") or []
        for index, text in enumerate(result.get("evidence") or []):
            cleaned = _clean_text(text)
            if not cleaned or cleaned.startswith("Étape indisponible"):
                continue
            source_item = sources[index] if index < len(sources) else {}
            # A documentary passage with report, page and exact text is usable
            # narrative evidence, but not a validated numeric KPI.
            source_item = {**source_item, "evidence_status": "partial"}
            source = _source(source_item, fallback_year=source_item.get("year"))
            duplicate = next(
                (
                    item for item in evidence
                    if item["domain"] == _qualitative_domain(query)
                    and _similar_text(item["text"], cleaned)
                ),
                None,
            )
            if duplicate:
                duplicate["sources"] = _deduplicate_sources(duplicate["sources"] + [source])
                duplicate["status"] = "corroborated"
                continue
            evidence.append({
                "id": f"qualitative:{len(evidence) + 1}",
                "evidence_type": "qualitative",
                "domain": _qualitative_domain(query),
                "subject": query,
                "text": cleaned,
                "status": "extracted",
                "sources": [source],
            })
    return evidence


def _collect_calculations(results: list[dict[str, Any]]) -> list[str]:
    calculations = []
    for result in results:
        if (result.get("step") or {}).get("kind") != "financial_series":
            continue
        for item in result.get("evidence") or []:
            if re.search(r"calcul[ée]|CAGR|Années sans donnée", item, re.I):
                calculations.append(_clean_text(item))
    return list(dict.fromkeys(calculations))


def _collect_calculation_records(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    seen = set()
    for result in results:
        if (result.get("step") or {}).get("kind") != "financial_series":
            continue
        for record in result.get("calculation_records") or []:
            key = (
                record.get("metric"),
                record.get("calculation"),
                record.get("start_year"),
                record.get("end_year"),
            )
            if key in seen:
                continue
            seen.add(key)
            records.append(dict(record))
    return records


def _build_external_evidence(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve structured market/valuation payloads outside document citations."""
    evidence = []
    for result in results:
        step = result.get("step") or {}
        kind = step.get("kind")
        if kind not in {"market_snapshot", "valuation"}:
            continue
        data = result.get("data")
        if not isinstance(data, dict):
            raw = next(iter(result.get("evidence") or []), None)
            try:
                data = json.loads(raw) if raw else None
            except (json.JSONDecodeError, TypeError):
                data = None
        if not isinstance(data, dict):
            continue
        evidence.append({
            "id": f"external:{len(evidence) + 1}",
            "evidence_type": "market_data" if kind == "market_snapshot" else "valuation",
            "subject": kind,
            "status": "structured_tool_output",
            "usable": True,
            "data": data,
        })
    return evidence


def build_evidence_pack(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Normalize parallel tool outputs into one Financial Evidence Pack."""
    facts, conflicts, missing = _build_financial_evidence(results)
    qualitative = _build_qualitative_evidence(results)
    external = _build_external_evidence(results)
    candidate_sources = _build_candidate_sources(results)
    sources = _deduplicate_sources([
        source
        for item in facts + qualitative
        for source in item.get("sources", [])
    ] + candidate_sources)
    requested_keys = {
        (fact["subject"], fact["fiscal_year"]) for fact in facts
    } | {
        (item["subject"], item["fiscal_year"]) for item in missing
    }
    usable_keys = {
        (fact["subject"], fact["fiscal_year"])
        for fact in facts if fact["usable"]
    }
    return {
        "version": "1.0",
        "facts": facts,
        "qualitative_evidence": qualitative,
        "external_evidence": external,
        # Calculations were produced before cross-source conflict detection. Do
        # not expose them when competing values exist, even if a source-priority
        # rule selected one candidate for narrative use.
        "calculations": [] if conflicts else _collect_calculations(results),
        "calculation_records": (
            [] if conflicts else _collect_calculation_records(results)
        ),
        "conflicts": conflicts,
        "missing_information": missing,
        "candidate_sources": candidate_sources,
        "sources": sources,
        "coverage": round(len(usable_keys) / len(requested_keys), 4) if requested_keys else None,
        "statistics": {
            "fact_count": len(facts),
            "usable_fact_count": sum(1 for fact in facts if fact["usable"]),
            "qualitative_evidence_count": len(qualitative),
            "external_evidence_count": len(external),
            "conflict_count": len(conflicts),
            "source_count": len(sources),
            "candidate_source_count": len(candidate_sources),
        },
    }


def response_sources(pack: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the source contract consumed by the API evidence preview."""
    return [
        {
            "document_id": source.get("document_id"),
            "page": source.get("page"),
            "year": source.get("publication_year"),
            "source": source.get("document"),
            "quote": source.get("quote", ""),
            "section": source.get("section"),
            "rank": source.get("retrieval_rank"),
            "verified": source.get("verified", False),
            "evidence_status": source.get("evidence_status", "candidate"),
            "used_in_answer": source.get("used_in_answer", False),
            "candidate_for": source.get("candidate_for"),
            "candidate_year": source.get("candidate_year"),
            "extraction_method": source.get("extraction_method"),
            "confidence": source.get("confidence"),
            "metric_name": source.get("metric_name"),
        }
        for source in pack.get("sources", [])
        if source.get("document") and source.get("page") is not None
    ]
