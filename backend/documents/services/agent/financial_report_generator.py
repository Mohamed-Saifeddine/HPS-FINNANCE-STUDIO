"""Evidence-bound financial report generation.

The generator is the final restitution layer. It consumes only validated
StateGraph outputs and formats them as a professional report; it does not
retrieve, calculate, or introduce new facts.
"""

from __future__ import annotations

import json
import re
from typing import Any

from documents.services.agent.llm_gateway import LLMProviderError, chat
from documents.services.agent.prompt_registry import render_prompt
from documents.services.agent.report_planner import (
    build_report_plan,
    normalize_report_configuration,
)


_REPORT_REQUEST_RE = re.compile(
    r"\b(?:g[ée]n[èe]re|g[ée]n[ée]rer|cr[ée]e|cr[ée]er|pr[ée]pare|pr[ée]parer|"
    r"produis|produire|fais(?:-moi)?|fait|faire|exporte|exporter|"
    r"r[ée]dige|construis)\b.{0,80}\b(?:rapport\s+financier|rapport\s+complet|"
    r"rapport\s+pdf|rapport\s+(?:sur|pour|de|des|d['’])|document\s+financier|livrable|note\s+(?:pour\s+)?"
    r"(?:le\s+)?comit[ée]\s+(?:de\s+)?direction|dossier\s+financier)\b|"
    r"\b(?:g[ée]n[èe]re|g[ée]n[ée]rer|fais(?:-moi)?|fait|faire|cr[ée]e|cr[ée]er|"
    r"pr[ée]pare|pr[ée]parer|r[ée]dige|r[ée]diger|produis|produire)\s+"
    r"(?:un|le|ce)?\s*rapport\b|"
    r"\b(?:rapport\s+financier|rapport\s+complet|rapport\s+pdf|livrable\s+financier)\b",
    re.I | re.S,
)


def should_generate_financial_report(question: str) -> bool:
    """Trigger only on explicit deliverable/report requests."""
    return bool(_REPORT_REQUEST_RE.search(question or ""))


def _strip_heading(text: str) -> str:
    return re.sub(r"^\s*#+\s+", "", text or "").strip()


def _first_nonempty(*values: str | None) -> str:
    for value in values:
        if value and value.strip():
            return value.strip()
    return ""


def _clean_report_objective(question: str) -> str:
    """Keep only the current request, never serialized conversation context."""
    value = " ".join((question or "").split())
    marker = re.search(r"\bNouvelle demande\s*:\s*", value, re.I)
    if marker:
        value = value[marker.end():].strip()
    return value


_DOCUMENT_NOISE_RE = re.compile(
    r"mentions\s+obligatoires\s+dans\s+le\s+rapport|"
    r"pages?\s+du?\s*rapport\s+financier\s+annuel|"
    r"[-_=|]{18,}",
    re.I,
)


def _sanitize_report_markdown(markdown: str) -> str:
    """Remove OCR/table-of-contents debris without rewriting valid evidence."""
    kept: list[str] = []
    for line in (markdown or "").splitlines():
        if _DOCUMENT_NOISE_RE.search(line):
            continue
        kept.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _display_period(periods: list[int] | None) -> str:
    values = sorted({int(year) for year in periods or [] if year})
    if not values:
        return ""
    if len(values) == 1:
        return str(values[0])
    return f"{values[0]}-{values[-1]}"


def _source_ref(source: dict[str, Any]) -> str | None:
    document = source.get("document") or source.get("source")
    page = source.get("page")
    if not document:
        return None
    return f"{document}, page {page}" if page else str(document)


def _collect_references(evidence_pack: dict[str, Any]) -> list[dict[str, Any]]:
    references: list[dict[str, Any]] = []
    seen = set()
    buckets = (
        evidence_pack.get("facts") or [],
        evidence_pack.get("qualitative_evidence") or [],
        evidence_pack.get("candidate_sources") or [],
    )
    for bucket in buckets:
        items = bucket if isinstance(bucket, list) else []
        for item in items:
            sources = item.get("sources") if isinstance(item, dict) else None
            if sources is None and isinstance(item, dict):
                sources = [item]
            for source in sources or []:
                reference = _source_ref(source)
                if not reference or reference in seen:
                    continue
                seen.add(reference)
                references.append({
                    "document_id": source.get("document_id"),
                    "reference": reference,
                    "quote": source.get("quote") or source.get("text") or "",
                    "status": source.get("evidence_status") or source.get("status") or "verified",
                })
    return references


def _metric_points(metric: dict[str, Any]) -> list[dict[str, Any]]:
    points = metric.get("series") or metric.get("points") or []
    return [
        point for point in points
        if isinstance(point, dict) and point.get("year") is not None
    ]


def _metric_value(point: dict[str, Any]) -> str:
    return (
        point.get("display_value")
        or point.get("formatted_value")
        or point.get("value_display")
        or str(point.get("value"))
    )


def _metric_reference(metric: dict[str, Any], year: int | None = None) -> str:
    for point in _metric_points(metric):
        if year is not None and point.get("year") != year:
            continue
        for source in point.get("sources") or []:
            reference = source.get("reference") or _source_ref(source)
            if reference:
                return reference
    for source in metric.get("sources") or []:
        reference = source.get("reference") or _source_ref(source)
        if reference:
            return reference
    return ""


def _infer_report_title(
    question: str,
    metrics: list[dict[str, Any]],
    comparative: dict[str, Any],
) -> str:
    periods = comparative.get("periods") or [
        point.get("year")
        for metric in metrics
        for point in _metric_points(metric)
    ]
    period = _display_period(periods)
    labels = [
        metric.get("label") or metric.get("metric")
        for metric in metrics
        if metric.get("label") or metric.get("metric")
    ]
    objective = (question or "").lower()
    if len(labels) == 1:
        label = labels[0]
        title = f"Analyse du {label.lower()} de HPS"
    elif labels:
        title = "Analyse des performances financières de HPS"
    else:
        title = "Rapport financier HPS"
    if "comit" in objective or "direction" in objective:
        title = f"{title} pour le comité de direction"
    if period:
        title = f"{title} ({period})"
    return title


def _metric_analysis_paragraph(metric: dict[str, Any]) -> str:
    label = metric.get("label") or metric.get("metric") or "Indicateur"
    trend = metric.get("trend") or {}
    points = sorted(_metric_points(metric), key=lambda point: point.get("year") or 0)
    period = _display_period([point.get("year") for point in points])
    direction = trend.get("direction") or "non déterminée"
    if not points:
        return (
            f"**{label}.** La tendance disponible est qualifiée de **{direction}**, "
            "mais la série validée ne contient pas assez de points pour détailler "
            "l'évolution annuelle."
        )

    first = points[0]
    last = points[-1]
    total = (trend.get("total_change") or {}).get("display_change")
    cagr = (trend.get("cagr") or {}).get("display_value")
    high = trend.get("high") or {}
    low = trend.get("low") or {}
    sentence = (
        f"**{label}.** Sur la période **{period}**, {label.lower()} passe de "
        f"**{_metric_value(first)}** en {first.get('year')} à "
        f"**{_metric_value(last)}** en {last.get('year')}. La trajectoire est "
        f"qualifiée de **{direction}**"
    )
    details = []
    if total:
        details.append(f"une variation cumulée de **{total}**")
    if cagr:
        details.append(f"un CAGR de **{cagr}**")
    if details:
        sentence += ", avec " + " et ".join(details)
    sentence += "."
    if high.get("display_value") and low.get("display_value"):
        sentence += (
            f" Le point haut est observé en **{high.get('year')}** "
            f"(**{high.get('display_value')}**), tandis que le point bas se situe "
            f"en **{low.get('year')}** (**{low.get('display_value')}**)."
        )
    references = " et ".join(
        dict.fromkeys(
            ref for ref in (
                _metric_reference(metric, first.get("year")),
                _metric_reference(metric, last.get("year")),
            ) if ref
        )
    )
    if references:
        sentence += f" Cette lecture s'appuie sur **{references}**."
    return sentence


def _metric_interpretation_paragraph(metric: dict[str, Any]) -> str:
    """Develop the annual reading without inventing an undocumented cause."""
    label = metric.get("label") or metric.get("metric") or "Indicateur"
    points = sorted(_metric_points(metric), key=lambda point: point.get("year") or 0)
    if len(points) < 2:
        return (
            f"La série de **{label.lower()}** ne permet pas encore une lecture "
            "pluriannuelle suffisamment robuste."
        )

    movements: list[tuple[int, float]] = []
    for previous, current in zip(points, points[1:]):
        try:
            previous_value = float(previous.get("value"))
            current_value = float(current.get("value"))
        except (TypeError, ValueError):
            continue
        if previous_value:
            movements.append((int(current["year"]), (current_value / previous_value - 1) * 100))

    if movements:
        increases = sum(change > 0 for _, change in movements)
        decreases = sum(change < 0 for _, change in movements)
        strongest = max(movements, key=lambda item: abs(item[1]))
        reading = (
            f"La lecture annuelle fait apparaître **{increases} hausse(s)** et "
            f"**{decreases} baisse(s)**. Le mouvement le plus marqué intervient en "
            f"**{strongest[0]}**, avec une évolution de **{strongest[1]:+.2f} %** "
            "par rapport à l'exercice précédent."
        )
    else:
        reading = (
            "Les valeurs publiées permettent de comparer les exercices, mais leur "
            "format ne permet pas de recalculer toutes les variations annuelles."
        )
    return (
        f"{reading} Pour l'analyse financière, cette trajectoire doit être lue avec "
        "les autres indicateurs de performance du rapport. Elle décrit une évolution "
        "observée et ne constitue pas, à elle seule, une preuve de causalité."
    )


def _normalize_report_markdown(markdown: str) -> str:
    """Keep generated headings on their own line for HTML and PDF renderers."""
    text = (markdown or "").strip()
    heading_body = re.compile(
        r"^(#{2,3}\s+[^\n.!?:]{3,90}?)(?=\s+(?:Le|La|Les|L['’]|Entre|Sur|En|Cette|Ce)\s)",
        re.M,
    )
    return heading_body.sub(r"\1\n\n", text)


def _report_output_is_complete(answer: str, brief: dict[str, Any]) -> bool:
    """Reject superficially formatted but materially incomplete reports."""
    if not answer.startswith("#"):
        return False
    plan = brief.get("report_plan") or {}
    selected = {
        item.get("id"): item
        for item in plan.get("sections") or []
        if item.get("selected")
    }
    required_headings = {
        "executive_summary": "## Résumé exécutif",
        "kpi_tables": "## Lecture des indicateurs financiers",
        "conclusion": "## Conclusion générale",
    }
    if any(
        section_id in selected and heading not in answer
        for section_id, heading in required_headings.items()
    ):
        return False
    for item in selected.values():
        if item.get("custom") and f"## {item.get('label')}" not in answer:
            return False
    metrics = (
        brief.get("key_metrics")
        or (brief.get("comparative_analysis") or {}).get("metrics")
        or []
    )
    minimum_words = min(2200, max(800, 450 + (220 * len(metrics))))
    return len(re.findall(r"\b[\wÀ-ÿ'-]+\b", answer)) >= minimum_words


def _metric_table_markdown(metric: dict[str, Any]) -> str:
    label = metric.get("label") or metric.get("metric") or "Indicateur"
    points = sorted(_metric_points(metric), key=lambda point: point.get("year") or 0)
    if len(points) < 2:
        return ""
    lines = [
        f"**Série retenue — {label} :**",
        "",
        f"| Année | {label} | Source |",
        "|---:|---:|---|",
    ]
    for point in points:
        year = point.get("year")
        reference = _metric_reference(metric, year)
        lines.append(
            f"| {year} | {_metric_value(point)} | {reference or 'Source validée'} |"
        )
    return "\n".join(lines)


def _metric_tables_markdown(metrics: list[dict[str, Any]]) -> str:
    tables = [
        table for metric in metrics[:8]
        if (table := _metric_table_markdown(metric))
    ]
    return "\n\n".join(tables)


def _inject_metric_tables(answer: str, tables_markdown: str) -> str:
    """Ensure KPI tables survive even when the LLM omits them."""
    if not tables_markdown.strip():
        return answer
    if "| Année |" in answer and ("Série retenue" in answer or "Tableau" in answer):
        return answer
    heading = "## Lecture des indicateurs financiers"
    if heading in answer:
        return answer.replace(heading, f"{heading}\n\n{tables_markdown.strip()}", 1)
    return f"{answer.strip()}\n\n{heading}\n\n{tables_markdown.strip()}"


def build_financial_report_brief(
    question: str,
    *,
    commentary: dict[str, Any] | None = None,
    executive_summary: dict[str, Any] | None = None,
    comparative_analysis: dict[str, Any] | None = None,
    evidence_pack: dict[str, Any] | None = None,
    evidence_verification: dict[str, Any] | None = None,
    chart_result: dict[str, Any] | None = None,
    management_claim_verification: dict[str, Any] | None = None,
    narrative_consistency: dict[str, Any] | None = None,
    outlook_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    commentary = commentary or {}
    executive_summary = executive_summary or {}
    comparative_analysis = comparative_analysis or {}
    evidence_pack = evidence_pack or {}
    chart_result = chart_result or {}
    management_claim_verification = management_claim_verification or {}
    narrative_consistency = narrative_consistency or {}
    outlook_verification = outlook_verification or {}
    commentary_brief = commentary.get("brief") or {}
    references = _collect_references(evidence_pack)
    clean_question = _clean_report_objective(question)
    key_metrics = (
        (executive_summary.get("brief") or {}).get("key_metrics")
        or (commentary_brief.get("comparative_analysis") or {}).get("metrics")
        or comparative_analysis.get("metrics")
        or []
    )
    title = _infer_report_title(clean_question, key_metrics, comparative_analysis)
    metric_tables = _metric_tables_markdown(key_metrics)
    report_plan = build_report_plan(
        clean_question,
        title=title,
        key_metrics=key_metrics,
        comparative_analysis=comparative_analysis,
        evidence_pack=evidence_pack,
        chart_result=chart_result,
        available_sections={
            "global_performance": bool(key_metrics),
            "commentary": bool(commentary.get("answer")),
            "claims": bool(management_claim_verification.get("answer")),
            "outlook": bool(outlook_verification.get("answer")),
            "market": bool(commentary_brief.get("external_evidence")),
            "insights": bool(commentary_brief.get("documented_drivers")),
            "explainability": bool(references),
            "traceability": bool(references),
            "appendices": bool(references),
        },
    )
    return {
        "version": "1.0",
        "title": title,
        "objective": clean_question,
        "report_plan": report_plan,
        "executive_summary": executive_summary.get("answer") or "",
        "financial_commentary": commentary.get("answer") or "",
        "comparative_analysis": comparative_analysis,
        "key_metrics": key_metrics,
        "metric_tables_markdown": metric_tables,
        "verified_facts": commentary_brief.get("verified_facts") or [],
        "validated_calculations": commentary_brief.get("validated_calculations") or [],
        "documented_drivers": commentary_brief.get("documented_drivers") or [],
        "documentary_context": commentary_brief.get("documentary_context") or [],
        "external_evidence": commentary_brief.get("external_evidence") or [],
        "conflicts": commentary_brief.get("conflicts") or [],
        "missing_information": commentary_brief.get("missing_information") or {},
        "verification": evidence_verification or {},
        "chart_markdown": _first_nonempty(
            re.search(r"!\[[^\]]*]\([^)]+\)", chart_result.get("answer") or "").group(0)
            if re.search(r"!\[[^\]]*]\([^)]+\)", chart_result.get("answer") or "")
            else None
        ),
        "references": references[:30],
        "management_claim_verification": management_claim_verification.get("answer") or "",
        "narrative_consistency": narrative_consistency.get("answer") or "",
        "outlook_verification": outlook_verification.get("answer") or "",
    }


def deterministic_financial_report(brief: dict[str, Any]) -> str:
    """Generate a complete Markdown report without adding new information."""
    title = _strip_heading(brief.get("title") or "Rapport financier HPS")
    comparative = brief.get("comparative_analysis") or {}
    periods = comparative.get("periods") or []
    plan = brief.get("report_plan") or {}
    selected = {
        item.get("id") for item in plan.get("sections") or []
        if item.get("selected")
    }
    metrics = brief.get("key_metrics") or []
    sections: list[str] = [f"# {title}"]
    if "scope" in selected:
        sections.extend([
            "", "## Cadre de l'analyse",
            f"Ce rapport répond à la demande suivante : **{brief.get('objective') or 'Analyse financière HPS'}**.",
            "**Périmètre** : seules les données validées par le pipeline d'analyse et leurs sources traçables sont utilisées.",
        ])
        if periods:
            sections.append(f"**Période couverte** : **{min(periods)}-{max(periods)}**.")
    if "executive_summary" in selected:
        sections.extend([
            "", "## Résumé exécutif",
            _first_nonempty(
                brief.get("executive_summary"), brief.get("financial_commentary"),
                "Les preuves validées sont insuffisantes pour produire une synthèse exécutive.",
            ),
        ])

    if metrics and "global_performance" in selected:
        sections.extend(["", "## Vue globale des performances"])
        for metric in metrics[:6]:
            sections.append(_metric_analysis_paragraph(metric))
            sections.append(_metric_interpretation_paragraph(metric))

    if metrics and "kpi_tables" in selected:
        sections.extend(["", "## Lecture des indicateurs financiers"])
        metric_tables = brief.get("metric_tables_markdown")
        if metric_tables:
            sections.append(metric_tables)
        for metric in metrics[:8]:
            sections.extend([
                "", f"### {metric.get('label') or metric.get('metric') or 'Indicateur'}",
                _metric_analysis_paragraph(metric),
                _metric_interpretation_paragraph(metric),
            ])

    if comparative.get("metrics") and "comparative" in selected:
        sections.extend(["", "## Analyse comparative"])
        periods = comparative.get("periods") or []
        if periods:
            sections.append(f"Période analysée : **{min(periods)}-{max(periods)}**.")
        for metric in comparative.get("metrics")[:6]:
            trend = metric.get("trend") or {}
            label = metric.get("label") or metric.get("metric")
            high = trend.get("high") or {}
            low = trend.get("low") or {}
            line = f"- **{label}** : {trend.get('direction', 'tendance non déterminée')}"
            if high.get("display_value") and low.get("display_value"):
                line += (
                    f"; point haut {high.get('year')} ({high.get('display_value')}) "
                    f"et point bas {low.get('year')} ({low.get('display_value')})"
                )
            sections.append(line + ".")

    commentary = brief.get("financial_commentary")
    if commentary and "commentary" in selected:
        sections.extend(["", "## Commentaire financier approfondi", commentary])

    if "documentary" in selected:
        narrative = brief.get("narrative_consistency")
        if narrative:
            sections.extend(["", "## Analyse documentaire", narrative])
        else:
            documentary = brief.get("documentary_context") or []
            if documentary:
                sections.extend(["", "## Analyse documentaire"])
                for item in documentary[:10]:
                    statement = " ".join(str(item.get("statement") or "").split())
                    references = [
                        source.get("reference") for source in item.get("sources") or []
                        if source.get("reference")
                    ]
                    citation = f" **{references[0]}**." if references else "."
                    sections.append(f"{statement}{citation}")

    if "risks" in selected:
        risks = [
            item for item in brief.get("documentary_context") or []
            if item.get("domain") == "risk"
        ]
        if risks:
            sections.extend(["", "## Analyse des risques"])
            for item in risks[:6]:
                reference = next((
                    source.get("reference") for source in item.get("sources") or []
                    if source.get("reference")
                ), None)
                sections.append(
                    f"- {item.get('statement')}" + (f" **{reference}**." if reference else ".")
                )

    if brief.get("management_claim_verification") and "claims" in selected:
        sections.extend([
            "", "## Vérification des affirmations du management",
            brief["management_claim_verification"],
        ])

    if brief.get("outlook_verification") and "outlook" in selected:
        sections.extend([
            "", "## Analyse des perspectives",
            brief["outlook_verification"],
        ])

    if brief.get("documented_drivers") and "insights" in selected:
        sections.extend(["", "## Insights documentés"])
        for item in brief["documented_drivers"][:6]:
            statement = " ".join(str(item.get("statement") or "").split())
            reference = next(
                (
                    source.get("reference")
                    for source in item.get("sources") or []
                    if source.get("reference")
                ),
                None,
            )
            sections.append(
                f"- {statement}" + (f" **{reference}**." if reference else ".")
            )

    if brief.get("external_evidence") and "market" in selected:
        sections.extend(["", "## Données externes"])
        for item in brief["external_evidence"][:4]:
            data = item.get("data") or {}
            display = data.get("display_values") or {}
            values = ", ".join(f"{key} {value}" for key, value in display.items())
            source = data.get("source") or item.get("provider") or "source externe"
            sections.append(f"- {values or 'Donnée externe disponible'}. Source : {source}.")

    if brief.get("chart_markdown") and "charts" in selected and (plan.get("options") or {}).get("include_charts", True):
        sections.extend(["", "## Graphiques et visualisations", brief["chart_markdown"]])

    if "explainability" in selected and brief.get("references"):
        sections.extend([
            "", "## Traçabilité des conclusions",
            "Les constats chiffrés proviennent des séries validées et les éléments "
            "qualitatifs restent rattachés aux passages documentaires cités. Les "
            "interprétations non étayées ne sont pas retenues.",
        ])

    limitations = []
    missing = brief.get("missing_information") or {}
    if any(missing.values()):
        limitations.append("Certaines données demandées restent manquantes ou non vérifiées.")
    if brief.get("conflicts"):
        limitations.append("Des contradictions sont signalées dans les preuves collectées.")
    if limitations and "limits" in selected:
        sections.extend(["", "## Limites", *[f"- {item}" for item in limitations]])

    references = brief.get("references") or []
    if references and ("traceability" in selected or "explainability" in selected) and (plan.get("options") or {}).get("include_sources", True):
        sections.extend(["", "## Traçabilité et références documentaires"])
        for index, reference in enumerate(references[:12], start=1):
            status = reference.get("status") or "verified"
            sections.append(f"{index}. **{reference['reference']}** — statut : {status}.")

    for custom in (item for item in plan.get("sections") or [] if item.get("custom") and item.get("selected")):
        sections.extend([
            "", f"## {custom.get('label') or 'Section personnalisée'}",
            f"Cette section répond à l'orientation validée suivante : **{custom.get('instructions') or custom.get('description')}**",
        ])
        for metric in metrics[:4]:
            sections.extend([
                _metric_analysis_paragraph(metric),
                _metric_interpretation_paragraph(metric),
            ])

    if "conclusion" in selected:
        directions = ", ".join(
            f"**{metric.get('label') or metric.get('metric')}** ({(metric.get('trend') or {}).get('direction', 'tendance non déterminée')})"
            for metric in metrics[:6]
        )
        conclusion = (
            f"La lecture consolidée met en évidence {directions}. "
            "Ces trajectoires s'apprécient conjointement : la progression "
            "d'un indicateur ne suffit pas à conclure à une amélioration globale si les "
            "ratios de rentabilité ou le résultat évoluent différemment. "
            "La conclusion reste bornée aux tendances validées, aux références "
            "documentaires et aux limites signalées dans ce rapport."
            if directions else
            "Les preuves disponibles ne permettent pas de formuler une conclusion financière détaillée."
        )
        sections.extend([
            "", "## Conclusion générale",
            conclusion,
        ])
    return _sanitize_report_markdown("\n".join(sections))


def prepare_financial_report(question: str, **kwargs) -> dict[str, Any]:
    """Prepare the evidence-bound brief and stop for human validation."""
    kwargs.pop("llm_trace", None)
    brief = build_financial_report_brief(question, **kwargs)
    plan = brief["report_plan"]
    selected = [item["label"] for item in plan["sections"] if item.get("selected")]
    answer = (
        "## Configuration du rapport\n\n"
        "L'analyse et les preuves sont prêtes. Le rapport n'a pas encore été rédigé. "
        "Validez maintenant sa structure et son format de livraison.\n\n"
        f"**Titre proposé :** {plan['title']}\n\n"
        f"**Sections présélectionnées :** {', '.join(selected)}."
    )
    return {"answer": answer, "brief": brief, "mode": "awaiting_human_validation"}


def generate_financial_report_from_brief(
    brief: dict[str, Any],
    configuration: dict[str, Any] | None = None,
    *,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate only after the user has validated the report plan."""
    brief = dict(brief or {})
    brief["report_plan"] = normalize_report_configuration(
        brief.get("report_plan") or {}, configuration
    )
    selected_sections = {
        item.get("id")
        for item in brief["report_plan"].get("sections") or []
        if item.get("selected")
    }
    fallback = deterministic_financial_report(brief)
    prompt = render_prompt(
        "financial_report_generator",
        REPORT_BRIEF=json.dumps(brief, ensure_ascii=False),
    )
    try:
        call = chat(
            [{"role": "user", "content": prompt}],
            purpose="financial_report", max_tokens=6500, temperature=0,
        )
        if llm_trace is not None:
            llm_trace.append(call.trace())
        answer = _sanitize_report_markdown(_normalize_report_markdown(call.content)).replace(
            "https://api.chart-image/", "/api/chart-image/"
        ).replace("http://api.chart-image/", "/api/chart-image/")
        if "kpi_tables" in selected_sections:
            answer = _inject_metric_tables(
                answer, brief.get("metric_tables_markdown") or ""
            )
        if (
            "charts" in selected_sections
            and brief.get("chart_markdown")
            and "/api/chart-image/" not in answer
        ):
            answer = f"{answer.rstrip()}\n\n## Graphiques et visualisations\n\n{brief['chart_markdown']}"
        if not _report_output_is_complete(answer, brief):
            answer, mode = fallback, "deterministic_completeness_fallback"
        else:
            mode = "llm_structured_report"
        return {"answer": answer, "brief": brief, "mode": mode}
    except (LLMProviderError, KeyError, TypeError, ValueError):
        return {"answer": fallback, "brief": brief, "mode": "deterministic_provider_fallback"}


def generate_financial_report(
    question: str,
    *,
    commentary: dict[str, Any] | None = None,
    executive_summary: dict[str, Any] | None = None,
    comparative_analysis: dict[str, Any] | None = None,
    evidence_pack: dict[str, Any] | None = None,
    evidence_verification: dict[str, Any] | None = None,
    chart_result: dict[str, Any] | None = None,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    brief = build_financial_report_brief(
        question,
        commentary=commentary,
        executive_summary=executive_summary,
        comparative_analysis=comparative_analysis,
        evidence_pack=evidence_pack,
        evidence_verification=evidence_verification,
        chart_result=chart_result,
    )
    return generate_financial_report_from_brief(
        brief, brief.get("report_plan", {}).get("options"), llm_trace=llm_trace
    )


def revise_financial_report_draft(
    draft_markdown: str,
    instruction: str,
    *,
    chart_markdown: str | None = None,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Revise an existing report draft without adding unverified facts."""
    draft = (draft_markdown or "").strip()
    if chart_markdown and "/api/chart-image/" not in draft:
        draft = f"{draft}\n\n## Graphiques et visualisations\n{chart_markdown.strip()}"
    prompt = render_prompt(
        "financial_report_revision",
        DRAFT=draft,
        INSTRUCTION=(instruction or "").strip(),
        OPTIONAL_CHART=chart_markdown or "Aucun nouveau graphique disponible.",
    )
    try:
        call = chat(
            [{"role": "user", "content": prompt}],
            purpose="financial_report",
            max_tokens=2600,
            temperature=0,
        )
        if llm_trace is not None:
            llm_trace.append(call.trace())
        answer = call.content.strip()
        if not answer.startswith("#"):
            answer = draft
            mode = "deterministic_format_fallback"
        else:
            mode = "llm_report_revision"
    except (LLMProviderError, KeyError, TypeError, ValueError):
        answer = draft
        mode = "deterministic_provider_fallback"
    return {"answer": answer, "mode": mode}
