"""Deterministic report planning and human validation helpers."""

from __future__ import annotations

import copy
import re
from typing import Any

_PDF_RE = re.compile(r"\bpdf\b", re.I)
_WORD_RE = re.compile(r"\b(?:word|docx)\b", re.I)
_MARKDOWN_RE = re.compile(r"\b(?:markdown|md)\b", re.I)

HPS_REPORT_PALETTE = {
    "id": "hps_violet_blue", "label": "HPS violet et bleu",
    "primary": "#7047EB", "secondary": "#4F8DF7", "accent": "#74C7F5",
    "positive": "#219653", "attention": "#F5A623", "risk": "#D9364F",
    "metadata": "#73798A",
}

DEFAULT_SECTION_IDS = {
    "executive_summary", "scope", "global_performance", "kpi_tables",
    "comparative", "commentary", "documentary", "risks", "outlook",
    "insights", "charts", "traceability", "limits", "conclusion",
}

SECTION_CATALOG = [
    ("executive_summary", "Résumé exécutif", "Les conclusions essentielles et les points d'attention."),
    ("scope", "Cadre de l'analyse", "La demande, la période et les limites du périmètre."),
    ("global_performance", "Vue globale des performances", "Une lecture transversale des indicateurs retenus."),
    ("kpi_tables", "Analyse détaillée des KPI", "Tableaux annuels et analyse développée de chaque indicateur."),
    ("comparative", "Analyse comparative", "Écarts, tendances, points hauts et points bas."),
    ("commentary", "Commentaire financier approfondi", "Interprétation professionnelle fondée sur les preuves validées."),
    ("documentary", "Analyse documentaire", "Explications qualitatives extraites des rapports."),
    ("claims", "Affirmations du management", "Vérification du discours de la direction face aux résultats publiés."),
    ("risks", "Analyse des risques", "Risques documentés et points de vigilance."),
    ("outlook", "Perspectives", "Objectifs annoncés et résultats observés ensuite."),
    ("market", "Données de marché", "Cours, valorisation et données externes datées."),
    ("insights", "Enseignements clés", "Faits saillants utiles à la décision."),
    ("charts", "Graphiques et visualisations", "Graphiques générés après validation de ce formulaire."),
    ("explainability", "Traçabilité des conclusions", "Lien entre affirmations, KPI, calculs et preuves."),
    ("traceability", "Références documentaires", "Rapports et pages utilisés pour construire le rapport."),
    ("limits", "Limites de l'analyse", "Données absentes, partielles ou non concluantes."),
    ("conclusion", "Conclusion générale", "Synthèse finale et implications décisionnelles."),
]


def _metric_labels(metrics: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(str(m.get("label") or m.get("metric")) for m in metrics if m.get("label") or m.get("metric")))


def _has_chart(chart_result: dict[str, Any] | None) -> bool:
    answer = (chart_result or {}).get("answer") or ""
    return "/api/chart-image/" in answer or "![Graphique]" in answer


def _chartable_metrics(
    metrics: list[dict[str, Any]],
    comparative_analysis: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Describe validated KPI series that can become report charts."""
    chartable = []
    seen = set()
    for metric in metrics:
        points = metric.get("series") or metric.get("points") or []
        years = [point.get("year") for point in points if isinstance(point, dict) and point.get("year") is not None]
        if len(years) < 2:
            continue
        seen.add(metric.get("metric"))
        chartable.append({
            "metric": metric.get("metric"),
            "label": metric.get("label") or metric.get("metric") or "Indicateur",
            "years": years,
        })
    # Comparative analysis stores its renderable values separately from the
    # trend summaries used as key_metrics. Accept that canonical shape too.
    for metric in (comparative_analysis or {}).get("chart_data") or []:
        metric_id = metric.get("metric")
        years = metric.get("labels") or []
        values = metric.get("values") or []
        if metric_id in seen or len(years) < 2 or len(years) != len(values):
            continue
        seen.add(metric_id)
        chartable.append({
            "metric": metric_id,
            "label": metric.get("label") or metric_id or "Indicateur",
            "years": years,
        })
    return chartable


def build_report_plan(
    question: str,
    *,
    title: str,
    key_metrics=None,
    comparative_analysis=None,
    evidence_pack=None,
    chart_result=None,
    available_sections=None,
) -> dict[str, Any]:
    """Build the editable proposal shown before report prose is generated."""
    key_metrics = key_metrics or []
    comparative_analysis = comparative_analysis or {}
    evidence_pack = evidence_pack or {}
    # Reports are always detailed. Audience presets used to silently remove
    # sections and made the human-validation form difficult to understand.
    selected = set(DEFAULT_SECTION_IDS)
    chartable_metrics = _chartable_metrics(key_metrics, comparative_analysis)
    chart_available = _has_chart(chart_result) or bool(chartable_metrics)
    if not chart_available:
        selected.discard("charts")
    readiness = {
        "kpi_tables": bool(key_metrics), "comparative": bool(comparative_analysis.get("metrics")),
        "documentary": bool(evidence_pack.get("qualitative_evidence")), "charts": chart_available,
    }
    readiness.update(available_sections or {})
    # Specialist sections requested by the user should not remain silently
    # unchecked once their upstream engine has produced usable content.
    for section_id in ("claims", "market", "explainability"):
        if readiness.get(section_id):
            selected.add(section_id)
    labels = _metric_labels(key_metrics)
    sections = []
    for section_id, label, description in SECTION_CATALOG:
        section = {"id": section_id, "label": label, "selected": section_id in selected,
                   "description": description, "available": True,
                   "data_ready": readiness.get(section_id, True)}
        if section_id == "kpi_tables":
            section["items"] = labels
        sections.append(section)
    requested_format = (
        "word" if _WORD_RE.search(question or "")
        else "markdown" if _MARKDOWN_RE.search(question or "")
        else "pdf"
    )
    return {
        "version": "2.0", "title": title, "status": "awaiting_human_validation",
        "message": "Choisissez la structure et les options avant de générer le brouillon.",
        "sections": sections,
        "chart": {
            "available": chart_available,
            "series": chartable_metrics,
            "series_labels": [item["label"] for item in chartable_metrics],
            "default_type": "bar",
            "default_colors": ["violet", "bleu", "turquoise", "orange", "vert", "rouge"],
        },
        "options": {
            "detail_level": "detaille", "writing_style": "analytique",
            "format": requested_format, "include_charts": "charts" in selected, "include_sources": True,
            "include_explainability": True, "include_unverified_data": False,
            "human_validation_required": True,
        },
    }


def normalize_report_configuration(plan: dict[str, Any], submitted: dict[str, Any] | None) -> dict[str, Any]:
    """Merge a user choice into the proposal while rejecting unknown values."""
    result = copy.deepcopy(plan or {})
    submitted = submitted or {}
    allowed_sections = {item["id"] for item in result.get("sections") or []}
    if isinstance(submitted.get("sections"), list):
        selected = set(submitted["sections"]) & allowed_sections
        for section in result.get("sections") or []:
            section["selected"] = section["id"] in selected
    options = result.setdefault("options", {})
    options["detail_level"] = "detaille"
    options["writing_style"] = "analytique"
    if submitted.get("format") in {"pdf", "word", "markdown"}:
        options["format"] = submitted["format"]
    for key in ("include_charts", "include_sources", "include_explainability", "include_unverified_data"):
        if isinstance(submitted.get(key), bool):
            options[key] = submitted[key]
    if submitted.get("chart_type") in {"bar", "bar_horizontal", "line", "pie", "area"}:
        options["chart_type"] = submitted["chart_type"]
    colors = submitted.get("chart_colors")
    allowed_colors = {"rouge", "bleu", "vert", "orange", "violet", "gris", "noir", "jaune", "turquoise"}
    if isinstance(colors, list):
        options["chart_colors"] = [color for color in colors if color in allowed_colors][:8]
    custom_sections = []
    for index, item in enumerate(submitted.get("custom_sections") or []):
        if not isinstance(item, dict):
            continue
        title = " ".join(str(item.get("title") or "").split())[:120]
        instructions = " ".join(str(item.get("instructions") or "").split())[:600]
        if title and instructions:
            custom_sections.append({
                "id": f"custom_{index + 1}", "label": title,
                "description": instructions, "instructions": instructions,
                "selected": True, "available": True, "custom": True,
            })
    result["sections"] = [
        section for section in result.get("sections") or [] if not section.get("custom")
    ] + custom_sections
    selected_ids = {
        section.get("id") for section in result.get("sections") or []
        if section.get("selected")
    }
    options["include_charts"] = "charts" in selected_ids and options.get("include_charts", True)
    options["human_validation_required"] = False
    result["status"] = "human_validated"
    return result
