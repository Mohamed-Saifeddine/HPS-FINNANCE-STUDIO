"""Deterministic comparative analysis over verified financial evidence.

The engine consumes an already built Financial Evidence Pack. It computes
period comparisons, trends and significant variances without an LLM, links
documented explanations when they exist, and emits bounded documentary search
steps when an analytical question still lacks an explanation.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict
from typing import Any

from documents.services.agent.financial_commentary import METRIC_LABELS
from documents.services.agent.report_comparison import format_report_comparison


_EXPLANATION_RE = re.compile(
    r"\b(?:expliqu\w*|pourquoi|raison\w*|facteur\w*|cause\w*|"
    r"attribu\w*|justifi\w*)\b",
    re.I,
)
_EXPLICIT_DRIVER_RE = re.compile(
    r"en raison de|gr[aâ]ce [àa]|du fait de|attribu\w*|s['’]explique\w*|"
    r"contribu\w*|impact\w*|sous l['’]effet|effet de|principalement d[uû]|"
    r"r[ée]sulte\w* de|li[ée]\w* [àa]",
    re.I,
)
# Cover both the noun (budget/budgets) and the common financial adjectives
# (budgété, budgétaire). They do not share the exact ``budget...`` spelling.
_BUDGET_RE = re.compile(r"\bbudg(?:et\w*|[ée]t\w*)\b", re.I)
_FORECAST_RE = re.compile(r"\b(?:forecast|pr[ée]vision\w*)\b", re.I)
_ACTUAL_RE = re.compile(
    r"\b(?:r[ée]alis[ée]\w*|r[ée]sultat\w*\s+r[ée]el(?:le)?\w*|"
    r"r[ée]sultat\w*\s+r[ée]ellement\s+obtenu\w*|actual)\b",
    re.I,
)
_RATIO_METRICS = {
    "roe", "roa", "operating_margin", "net_margin", "ebitda_margin",
}
_METRIC_ALIASES = {
    "revenue": ("chiffre d'affaires", "chiffres d'affaires", "revenue"),
    "net_income": ("résultat net", "resultat net", "net income"),
    "ebitda": ("ebitda",),
    "ebit": ("résultat d'exploitation", "resultat d'exploitation", "ebit"),
    "assets": ("actif", "assets"),
    "liabilities": ("passif", "dette", "liabilities"),
    "equity": ("capitaux propres", "equity"),
    "cash_flow": ("flux de trésorerie", "cash flow"),
    "cash": ("trésorerie", "disponibilités", "cash"),
    "working_capital": ("fonds de roulement", "working capital"),
    "net_debt": ("dette nette", "endettement net", "net debt"),
    "roe": ("roe", "rentabilité des capitaux propres"),
    "roa": ("roa", "rentabilité des actifs"),
    "operating_margin": ("marge opérationnelle", "marge d'exploitation"),
    "net_margin": ("marge nette",),
    "ebitda_margin": ("marge ebitda",),
}


def _fold(value: str) -> str:
    value = "".join(
        char for char in unicodedata.normalize("NFKD", value or "")
        if not unicodedata.combining(char)
    ).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value).split())


def _format_value(metric: str, value: float) -> str:
    if metric in _RATIO_METRICS:
        return f"{value:.2f} %".replace(".", ",")
    amount = f"{value / 1_000_000:,.1f}".replace(",", " ").replace(".", ",")
    return f"{amount} M MAD"


def _source_reference(source: dict[str, Any]) -> str | None:
    document = source.get("document") or source.get("source")
    page = source.get("page")
    if not document:
        return None
    return f"{document}, page {page}" if page is not None else str(document)


def _compact_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact = []
    seen = set()
    for source in sources:
        reference = _source_reference(source)
        key = (source.get("document_id"), source.get("page"), reference)
        if key in seen:
            continue
        seen.add(key)
        compact.append({
            "document_id": source.get("document_id"),
            "page": source.get("page"),
            "reference": reference,
            "quote": source.get("quote") or "",
            "status": source.get("evidence_status") or (
                "verified" if source.get("verified") else "partial"
            ),
        })
    return compact


def _change(metric: str, previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    start = float(previous["value"])
    end = float(current["value"])
    absolute = end - start
    percentage = None if start == 0 else absolute / abs(start) * 100
    if metric in _RATIO_METRICS:
        significant = abs(absolute) >= 2.0
        display = f"{absolute:+.2f} point(s)".replace(".", ",")
    else:
        significant = percentage is None or abs(percentage) >= 10.0
        display = (
            f"{percentage:+.2f} %".replace(".", ",")
            if percentage is not None else _format_value(metric, absolute)
        )
    return {
        "start_year": previous["year"],
        "end_year": current["year"],
        "start_value": start,
        "end_value": end,
        "absolute_change": absolute,
        "display_absolute_change": _format_value(metric, absolute),
        "percentage_change": round(percentage, 4) if percentage is not None else None,
        "display_change": display,
        "direction": "hausse" if absolute > 0 else "baisse" if absolute < 0 else "stable",
        "significant": significant,
    }


def _trend(metric: str, values: list[dict[str, Any]], changes: list[dict[str, Any]]) -> dict[str, Any]:
    high = max(values, key=lambda item: item["value"])
    low = min(values, key=lambda item: item["value"])
    directions = [
        1 if item["absolute_change"] > 0 else -1 if item["absolute_change"] < 0 else 0
        for item in changes
    ]
    non_zero = [direction for direction in directions if direction]
    if not non_zero:
        direction = "stable"
    elif all(item > 0 for item in non_zero):
        direction = "croissante"
    elif all(item < 0 for item in non_zero):
        direction = "décroissante"
    elif any(first != second for first, second in zip(non_zero, non_zero[1:])):
        direction = "volatile"
    else:
        direction = "mixte"
    turning_points = [
        changes[index]["start_year"]
        for index in range(1, len(changes))
        if directions[index - 1] and directions[index]
        and directions[index - 1] != directions[index]
    ]
    result = {
        "direction": direction,
        "high": {"year": high["year"], "value": high["value"], "display_value": high["display_value"]},
        "low": {"year": low["year"], "value": low["value"], "display_value": low["display_value"]},
        "turning_points": turning_points,
    }
    first, last = values[0], values[-1]
    total = _change(metric, first, last)
    result["total_change"] = total
    periods = last["year"] - first["year"]
    if periods > 0 and first["value"] > 0 and last["value"] > 0:
        cagr = ((last["value"] / first["value"]) ** (1 / periods) - 1) * 100
        result["cagr"] = {
            "value": round(cagr, 4),
            "display_value": f"{cagr:+.2f} %".replace(".", ","),
            "periods": periods,
        }
    else:
        result["cagr"] = None
    return result


def _matches_metric(metric: str, value: str) -> bool:
    folded = _fold(value)
    aliases = _METRIC_ALIASES.get(metric) or (METRIC_LABELS.get(metric, metric),)
    return any(_fold(alias) in folded for alias in aliases)


def _driver_for_change(
    metric: str,
    change: dict[str, Any],
    qualitative: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    matches = []
    for item in qualitative:
        text = " ".join(str(item.get("text") or "").split())
        if not text or not _EXPLICIT_DRIVER_RE.search(text):
            continue
        if not _matches_metric(metric, text):
            continue
        years = {int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", text)}
        expected = {change["start_year"], change["end_year"]}
        if years and not years.intersection(expected):
            continue
        matches.append({
            "statement": text,
            "sources": _compact_sources(item.get("sources") or []),
        })
    return matches


def _targeted_steps(
    question: str,
    analyses: list[dict[str, Any]],
    *,
    search_done: bool,
) -> list[dict[str, Any]]:
    if search_done or not _EXPLANATION_RE.search(question or ""):
        return []
    candidates = []
    for analysis in analyses:
        for change in analysis["significant_variances"]:
            if change.get("documented_explanations"):
                continue
            magnitude = abs(change.get("percentage_change") or change["absolute_change"])
            candidates.append((magnitude, analysis, change))
    candidates.sort(key=lambda item: item[0], reverse=True)
    limit = max(0, int(os.environ.get("COMPARATIVE_MAX_TARGETED_SEARCHES", "2")))
    steps = []
    for index, (_magnitude, analysis, change) in enumerate(candidates[:limit], start=1):
        label = analysis["label"]
        start_year = change["start_year"]
        end_year = change["end_year"]
        steps.append({
            "id": f"comparative_driver_{index}_{analysis['metric']}_{end_year}",
            "kind": "document_search",
            "query": (
                f"HPS {label} variation entre {start_year} et {end_year} "
                "raisons facteurs explication management"
            ),
            # The later report normally comments on the change from N-1 to N.
            "years": [end_year],
            "comparative_target": {
                "metric": analysis["metric"],
                "start_year": start_year,
                "end_year": end_year,
            },
        })
    return steps


def _comparison_type(question: str, metric_count: int, year_count: int) -> str:
    if (
        _BUDGET_RE.search(question or "")
        and _FORECAST_RE.search(question or "")
        and _ACTUAL_RE.search(question or "")
    ):
        return "budget_forecast_vs_actual"
    if _BUDGET_RE.search(question or "") and _ACTUAL_RE.search(question or ""):
        return "budget_vs_actual"
    if _FORECAST_RE.search(question or "") and _ACTUAL_RE.search(question or ""):
        return "forecast_vs_actual"
    if metric_count > 1:
        return "multi_metric"
    if year_count > 1:
        return "multi_period"
    return "point_in_time"


def requested_comparison_type(question: str) -> str | None:
    """Return an explicit non-historical comparison requested by the user."""
    if (
        _BUDGET_RE.search(question or "")
        and _FORECAST_RE.search(question or "")
        and _ACTUAL_RE.search(question or "")
    ):
        return "budget_forecast_vs_actual"
    if _BUDGET_RE.search(question or "") and _ACTUAL_RE.search(question or ""):
        return "budget_vs_actual"
    if _FORECAST_RE.search(question or "") and _ACTUAL_RE.search(question or ""):
        return "forecast_vs_actual"
    return None


def should_use_comparative_workflow(question: str) -> bool:
    """Route analysis-shaped comparisons to the Comparative Analysis Engine.

    A one-KPI historical lookup/comparison stays on the faster deterministic
    series path. The StateGraph is reserved for requests that need evidence
    composition, commentary, an unavailable-plan response, or a multi-series
    visualization.
    """
    from documents.services.agent.query_normalizer import normalize_query

    normalized = normalize_query(question or "")
    metrics = normalized.get("metrics") or []
    chart_requested = bool(re.search(
        r"\b(?:graphe|graphique|courbe|barres?|camembert|diagramme|aire)\b",
        question or "",
        re.I,
    ))
    if requested_comparison_type(question):
        return True
    if len(metrics) >= 2:
        return True
    return bool(
        metrics
        and _EXPLANATION_RE.search(question or "")
        and re.search(r"\b(?:[ée]cart\w*|variation\w*|tendance\w*|compar\w*)\b", question or "", re.I)
    ) or bool(chart_requested and len(metrics) >= 2)


def build_comparative_analysis(
    question: str,
    evidence_pack: dict[str, Any],
    *,
    search_done: bool = False,
) -> dict[str, Any]:
    """Build one auditable Comparative Analysis Pack from verified facts."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fact in evidence_pack.get("facts") or []:
        if not fact.get("usable") or fact.get("fiscal_year") is None:
            continue
        metric = fact.get("subject")
        grouped[metric].append({
            "year": int(fact["fiscal_year"]),
            "value": float(fact["value"]),
            "display_value": _format_value(metric, float(fact["value"])),
            "sources": _compact_sources(fact.get("sources") or []),
        })

    qualitative = evidence_pack.get("qualitative_evidence") or []
    analyses = []
    all_years = set()
    for metric, raw_values in sorted(grouped.items()):
        by_year = {}
        for item in sorted(raw_values, key=lambda value: value["year"]):
            by_year.setdefault(item["year"], item)
        values = list(by_year.values())
        all_years.update(item["year"] for item in values)
        changes = [
            _change(metric, previous, current)
            for previous, current in zip(values, values[1:])
        ]
        significant = []
        for change in changes:
            if not change["significant"]:
                continue
            change = dict(change)
            change["documented_explanations"] = _driver_for_change(
                metric, change, qualitative
            )
            significant.append(change)
        analysis = {
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "values": values,
            "changes": changes,
            "significant_variances": significant,
            "trend": _trend(metric, values, changes) if len(values) >= 2 else None,
        }
        analyses.append(analysis)

    comparison_type = _comparison_type(question, len(analyses), len(all_years))
    unavailable = comparison_type in {
        "budget_vs_actual",
        "forecast_vs_actual",
        "budget_forecast_vs_actual",
    }
    explanation_requested = bool(_EXPLANATION_RE.search(question or ""))
    targeted = _targeted_steps(question, analyses, search_done=search_done)
    missing_explanations = [
        {
            "metric": analysis["metric"],
            "start_year": change["start_year"],
            "end_year": change["end_year"],
        }
        for analysis in analyses
        for change in analysis["significant_variances"]
        if not change.get("documented_explanations")
    ]
    return {
        "version": "1.0",
        "comparison_type": comparison_type,
        "status": "not_available" if unavailable else "complete" if analyses else "insufficient",
        "periods": sorted(all_years),
        "metrics": analyses,
        "chart_data": [
            {
                "metric": analysis["metric"],
                "label": analysis["label"],
                "labels": [str(item["year"]) for item in analysis["values"]],
                "values": [item["value"] for item in analysis["values"]],
            }
            for analysis in analyses
        ],
        "missing_explanations": missing_explanations,
        "targeted_search_steps": targeted,
        "search_done": search_done,
        "explanation_requested": explanation_requested,
        "limitations": (
            ["Aucune donnée Budget/Forecast validée n'est disponible dans l'Evidence Pack."]
            if unavailable else []
        ),
    }


def build_report_vintage_pack(comparison: dict[str, Any]) -> dict[str, Any]:
    """Expose the existing report-vintage comparison through the same contract."""
    rows = []
    for row in comparison.get("rows") or []:
        old = float(row["older_value"])
        difference = float(row["difference"])
        percentage = None if old == 0 else difference / abs(old) * 100
        rows.append({
            **row,
            "percentage_difference": round(percentage, 4) if percentage is not None else None,
            "display_difference": "0" if row["matches"] else _format_value(row["metric"], difference),
        })
    return {
        "version": "1.0",
        "comparison_type": "report_vintage",
        "status": "complete" if rows else "insufficient",
        "exercise_year": comparison.get("exercise_year"),
        "newer_report_year": comparison["newer_document"].year,
        "older_report_year": comparison["older_document"].year,
        "rows": rows,
        "sources": comparison.get("sources") or [],
        "answer": format_report_comparison({**comparison, "rows": rows}),
    }
