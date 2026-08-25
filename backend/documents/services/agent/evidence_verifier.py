"""Deterministic quality gate for a Financial Evidence Pack.

The Evidence Builder normalizes and groups tool outputs. This module does not
repeat that work: it compares the resulting pack with the execution plan and
decides whether synthesis may continue, a targeted retry is useful, or the
available evidence must be presented with an explicit limitation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


MAX_EVIDENCE_RETRIES = 2


def _step_signature(step: dict[str, Any]) -> str:
    return "|".join([
        str(step.get("kind") or ""),
        str(step.get("metric") or ""),
        str(step.get("query") or "").strip().lower(),
        ",".join(map(str, step.get("years") or [])),
    ])


def _valid_document_source(source: dict[str, Any]) -> bool:
    page = source.get("page")
    return bool(
        source.get("document_id") is not None
        and isinstance(page, int)
        and page > 0
        and str(source.get("quote") or "").strip()
    )


def _financial_requirements(plan: dict[str, Any]) -> set[tuple[str, int]]:
    return {
        (step["metric"], int(year))
        for step in plan.get("steps") or []
        if step.get("kind") == "financial_series" and step.get("metric")
        for year in step.get("years") or []
    }


def _usable_financial_keys(pack: dict[str, Any]) -> set[tuple[str, int]]:
    return {
        (fact.get("subject"), int(fact["fiscal_year"]))
        for fact in pack.get("facts") or []
        if fact.get("usable")
        and fact.get("fiscal_year") is not None
        and any(_valid_document_source(source) for source in fact.get("sources") or [])
    }


def _missing_document_steps(
    plan: dict[str, Any], results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    missing = []
    for step in plan.get("steps") or []:
        if step.get("kind") != "document_search":
            continue
        signature = _step_signature(step)
        attempts = [
            result for result in results
            if _step_signature(result.get("step") or {}) == signature
        ]
        valid_attempt = any(
            any(
                item and not str(item).startswith("Étape indisponible")
                for item in result.get("evidence") or []
            )
            and any(
                _valid_document_source(source)
                for source in result.get("sources") or []
            )
            for result in attempts
        )
        if not valid_attempt:
            missing.append(step)
    return missing


def _external_by_type(pack: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pack.get("external_evidence") or []:
        grouped[str(item.get("evidence_type"))].append(item)
    return grouped


def _market_is_valid(items: list[dict[str, Any]]) -> bool:
    for item in items:
        data = item.get("data") or {}
        provider = data.get("provider") or data.get("source")
        retrieved_at = data.get("retrieved_at") or data.get("scraped_at")
        has_value = any(
            data.get(key) is not None
            for key in ("price", "market_cap", "pe_ratio_source", "eps", "beta")
        )
        if not data.get("error") and provider and retrieved_at and has_value:
            return True
    return False


def _valuation_is_valid(items: list[dict[str, Any]]) -> bool:
    for item in items:
        data = item.get("data") or {}
        if data.get("error"):
            continue
        has_result = data.get("ev_ebitda") is not None or data.get("altman_z") is not None
        has_explicit_limit = bool(data.get("ev_ebitda_note") or data.get("altman_z_note"))
        if has_result or has_explicit_limit:
            return True
    return False


def _invalid_document_sources(pack: dict[str, Any]) -> list[dict[str, Any]]:
    invalid = []
    for item in (pack.get("facts") or []) + (pack.get("qualitative_evidence") or []):
        if item.get("evidence_type") not in {"kpi", "qualitative"}:
            continue
        sources = item.get("sources") or []
        if not sources or not any(_valid_document_source(source) for source in sources):
            invalid.append({
                "evidence_id": item.get("id"),
                "subject": item.get("subject"),
                "fiscal_year": item.get("fiscal_year"),
                "reason": "document_page_quote_required",
            })
    return invalid


def _unresolved_conflicts(pack: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        conflict for conflict in pack.get("conflicts") or []
        if not conflict.get("selected_fact_id")
    ]


def _targeted_steps(
    plan: dict[str, Any],
    missing_financial: list[dict[str, Any]],
    missing_documents: list[dict[str, Any]],
    missing_external: list[str],
    conflicts: list[dict[str, Any]],
    attempted_signatures: set[str],
    retry_count: int,
) -> list[dict[str, Any]]:
    candidates = []
    grouped_years: dict[str, set[int]] = defaultdict(set)
    for item in missing_financial:
        grouped_years[item["subject"]].add(int(item["fiscal_year"]))
    for conflict in conflicts:
        grouped_years[conflict["subject"]].add(int(conflict["fiscal_year"]))
    for metric, years in grouped_years.items():
        candidates.append({
            "id": f"verify_financial_{retry_count + 1}_{metric}",
            "kind": "financial_series",
            "metric": metric,
            "years": sorted(years),
        })

    for index, step in enumerate(missing_documents, start=1):
        candidates.append({
            "id": f"verify_document_{retry_count + 1}_{index}",
            "kind": "document_search",
            "query": step.get("query") or plan.get("objective") or "HPS",
            "years": step.get("years") or [],
        })

    if "market_data" in missing_external:
        candidates.append({
            "id": f"verify_market_{retry_count + 1}",
            "kind": "market_snapshot",
        })

    # Re-running a deterministic valuation with unchanged accounting inputs
    # cannot create missing components. Its explicit limitation is therefore a
    # final result, not a useful retry.
    return [
        step for step in candidates
        if _step_signature(step) not in attempted_signatures
    ]


def verify_evidence(
    plan: dict[str, Any],
    evidence_pack: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    retry_count: int = 0,
    attempted_signatures: set[str] | None = None,
    max_retries: int = MAX_EVIDENCE_RETRIES,
) -> dict[str, Any]:
    """Return a workflow decision for one built evidence pack."""
    attempted = set(attempted_signatures or set())
    required_financial = _financial_requirements(plan)
    usable_financial = _usable_financial_keys(evidence_pack)
    missing_financial = [
        {"subject": metric, "fiscal_year": year}
        for metric, year in sorted(required_financial - usable_financial)
    ]
    missing_documents = _missing_document_steps(plan, results)
    invalid_sources = _invalid_document_sources(evidence_pack)
    conflicts = _unresolved_conflicts(evidence_pack)

    external = _external_by_type(evidence_pack)
    kinds = {step.get("kind") for step in plan.get("steps") or []}
    missing_external = []
    if "market_snapshot" in kinds and not _market_is_valid(external.get("market_data", [])):
        missing_external.append("market_data")
    if "valuation" in kinds and not _valuation_is_valid(external.get("valuation", [])):
        missing_external.append("valuation")

    required_count = (
        len(required_financial)
        + sum(step.get("kind") == "document_search" for step in plan.get("steps") or [])
        + int("market_snapshot" in kinds)
        + int("valuation" in kinds)
    )
    missing_count = (
        len(missing_financial) + len(missing_documents) + len(missing_external)
    )
    coverage = (
        max(0.0, (required_count - missing_count) / required_count)
        if required_count else 1.0
    )
    source_validity = 1.0 if not invalid_sources else max(
        0.0,
        1.0 - len(invalid_sources) / max(1, len(evidence_pack.get("facts") or []) + len(evidence_pack.get("qualitative_evidence") or [])),
    )
    coherence = 1.0 if not conflicts else 0.0
    confidence = round(0.6 * coverage + 0.25 * source_validity + 0.15 * coherence, 4)

    retry_steps = _targeted_steps(
        plan,
        missing_financial,
        missing_documents,
        missing_external,
        conflicts,
        attempted,
        retry_count,
    )
    has_gaps = bool(missing_financial or missing_documents or missing_external or invalid_sources)
    if (has_gaps or conflicts) and retry_steps and retry_count < max_retries:
        status = "retry"
        reason = "Des preuves manquent ou restent ambiguës ; une recherche ciblée est requise."
    elif conflicts:
        status = "conflicting"
        reason = "Des valeurs de même périmètre restent contradictoires après vérification."
    elif has_gaps:
        status = "insufficient"
        reason = "Certaines exigences ne disposent pas de preuves valides après les recherches autorisées."
    else:
        status = "complete"
        reason = "Toutes les exigences du plan disposent de preuves traçables et cohérentes."

    return {
        "status": status,
        "ready_for_synthesis": status in {"complete", "conflicting"},
        "coverage": round(coverage, 4),
        "confidence": confidence,
        "missing_requirements": {
            "financial": missing_financial,
            "documentary": [step.get("id") for step in missing_documents],
            "external": missing_external,
        },
        "unresolved_conflicts": conflicts,
        "invalid_sources": invalid_sources,
        "targeted_steps": retry_steps,
        "retry_count": retry_count,
        "reason": reason,
    }


def step_signature(step: dict[str, Any]) -> str:
    """Public stable signature used by the StateGraph retry guard."""
    return _step_signature(step)
