"""Evidence-bound financial commentary generation.

This component runs after evidence verification. It never retrieves, extracts,
or calculates: it turns an already validated Evidence Pack into a compact
commentary brief, then asks the synthesis model to express that brief in
professional French. A deterministic fallback is used whenever the model adds
an unsupported number, an unknown citation, or an ungrounded causal claim.
"""

from __future__ import annotations

import json
import re
from typing import Any

from documents.services.agent.llm_gateway import LLMProviderError, chat
from documents.services.agent.prompt_registry import render_prompt


METRIC_LABELS = {
    "revenue": "Chiffre d'affaires",
    "net_income": "Résultat net",
    "ebitda": "EBITDA",
    "ebit": "Résultat d'exploitation",
    "assets": "Total des actifs",
    "liabilities": "Total des passifs",
    "equity": "Capitaux propres",
    "cash_flow": "Flux de trésorerie",
    "cash": "Trésorerie",
    "working_capital": "Fonds de roulement",
    "net_debt": "Dette nette",
    "roe": "ROE",
    "roa": "ROA",
    "operating_margin": "Marge opérationnelle",
    "net_margin": "Marge nette",
    "ebitda_margin": "Marge EBITDA",
}
CALCULATION_LABELS = {
    "absolute_change": "variation absolue",
    "percentage_change": "variation",
    "cagr": "CAGR",
}

_EXECUTIVE_RE = re.compile(
    r"\b(?:bref|bri[eè]vement|synth[ée]tique|en bref|r[ée]sum[ée]|dirigeant|ex[ée]cutif|rapide)\b",
    re.I,
)
_DETAILED_RE = re.compile(
    r"\b(?:en d[ée]tail|d[ée]taill(?:[ée]e?s?)?|approfondi(?:e|es|s)?|exhausti(?:f|ve|fs|ves)|"
    r"analyse compl[èe]te|explique chaque|analyste|contr[oô]leur)\b",
    re.I,
)
_EXPLICIT_DRIVER_RE = re.compile(
    r"en raison de|gr[aâ]ce [àa]|du fait de|attribu\w*|s['’]explique\w*|"
    r"contribu\w*|impact\w*|sous l['’]effet|effet de|principalement d[uû]",
    re.I,
)
_CAUSAL_OUTPUT_RE = re.compile(
    r"en raison de|gr[aâ]ce [àa]|du fait de|attribu\w*|s['’]explique\w*|"
    r"a (?:provoqu|caus|entra[iî]n|permis|contribu)|impact direct|sous l['’]effet|"
    r"soutenu\w* par|port[ée]\w* par|r[ée]sulte\w* de",
    re.I,
)
_SPECULATIVE_DRIVER_RE = re.compile(
    r"d[ée]fis? potentiels?|pourrait (?:s['’]expliquer|provenir|r[ée]sulter)|"
    r"pourrait [êe]tre (?:influenc|li[ée]|associ)|pourrait (?:refl[ée]ter|indiquer|traduire)|"
    r"probablement (?:li[ée]|d[uû])|vraisemblablement|semble s['’]expliquer|"
    r"soul[èe]ve des questions? sur|n[ée]cessit\w* une attention .*facteur|"
    r"gestion des co[uû]ts|pression sur les co[uû]ts",
    re.I,
)
_NUMBER_RE = re.compile(r"(?<![\w])[-+]?\d+(?:[\s\u00a0]\d{3})*(?:[.,]\d+)?")
_REFERENCE_RE = re.compile(
    r"\b(?:Rapport|Pr[ée]sentation|Communiqu[ée]|Document|Formulaire)\b[^\n;\]]{0,90}?"
    r"(?:,\s*)?(?:p\.?|page)\s*(\d+)",
    re.I,
)
_CALCULATION_SUPPORT_RE = re.compile(
    r"(?:souten\w*|soutenu\w*|confirm\w*|corrobor\w*)\s+par\s+(?:un\s+)?"
    r"(?:taux\s+de\s+croissance\s+annuel\s+compos[ée]|cagr|"
    r"(?:des\s+)?(?:variations|[ée]volutions)(?:\s+\w+){0,3})",
    re.I,
)
_DECLINE_CONTEXT_RE = re.compile(
    r"\b(?:baisse|recul|diminution|contraction|repli|chute)\s+(?:totale?\s+)?(?:de\s+)?$",
    re.I,
)
_DOCUMENTED_CLAIM_RE = re.compile(
    r"(?:est|sont|reste|restent)\s+(?:explicitement\s+)?document[ée]\w*|"
    r"(?:facteur|explication|cause)\w*\s+(?:explicitement\s+)?document[ée]\w*",
    re.I,
)


def commentary_detail_level(question: str) -> str:
    """Choose response depth from explicit wording, without an LLM call."""
    if _DETAILED_RE.search(question or ""):
        return "detailed"
    if _EXECUTIVE_RE.search(question or ""):
        return "executive"
    # Commentary is reached for analytical/composed requests; simple lookups
    # are already served by deterministic fast paths.
    return "detailed"


def _source_reference(source: dict[str, Any]) -> str | None:
    document = source.get("document") or source.get("source")
    page = source.get("page")
    if not document:
        return None
    return f"{document}, page {page}" if page else str(document)


def _compact_source(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_id": source.get("document_id"),
        "reference": _source_reference(source),
        "quote": source.get("quote") or "",
        "status": source.get("evidence_status") or (
            "verified" if source.get("verified") else "partial"
        ),
        "used_in_answer": source.get("used_in_answer", True),
    }


def _usable_facts(evidence_pack: dict[str, Any]) -> list[dict[str, Any]]:
    facts = []
    for fact in evidence_pack.get("facts") or []:
        if not fact.get("usable"):
            continue
        compact_fact = {
            "subject": fact.get("subject"),
            "label": METRIC_LABELS.get(fact.get("subject"), fact.get("subject")),
            "fiscal_year": fact.get("fiscal_year"),
            "period": fact.get("period"),
            "scope": fact.get("scope"),
            "value": fact.get("value"),
            "unit": fact.get("unit"),
            "currency": fact.get("currency"),
            "status": fact.get("status"),
            "sources": [
                _compact_source(source) for source in fact.get("sources") or []
                if source.get("evidence_status") != "rejected"
            ],
        }
        # Give the model the same human-readable representation used by the
        # deterministic fallback. This lets the grounding guard accept a
        # harmless conversion from raw MAD to millions of MAD.
        compact_fact["display_value"] = _format_value(compact_fact)
        facts.append(compact_fact)
    return sorted(facts, key=lambda item: (str(item["subject"]), item["fiscal_year"] or 0))


def _documentary_evidence(evidence_pack: dict[str, Any]):
    drivers = []
    context = []
    for item in evidence_pack.get("qualitative_evidence") or []:
        text = " ".join(str(item.get("text") or "").split())
        if not text:
            continue
        record = {
            "domain": item.get("domain"),
            "subject": item.get("subject"),
            "statement": text,
            "sources": [_compact_source(source) for source in item.get("sources") or []],
        }
        if _EXPLICIT_DRIVER_RE.search(text):
            drivers.append(record)
        else:
            context.append(record)
    return drivers, context


def _compact_external_evidence(evidence_pack: dict[str, Any]) -> list[dict[str, Any]]:
    """Add auditable display values for structured market evidence."""
    compact = []
    for item in evidence_pack.get("external_evidence") or []:
        record = dict(item)
        data = dict(item.get("data") or {})
        display = {}
        if data.get("price") is not None:
            display["price"] = f"{float(data['price']):.2f} MAD".replace(".", ",")
        if data.get("market_cap") is not None:
            display["market_cap"] = (
                f"{float(data['market_cap']) / 1_000_000_000:.2f} Md MAD"
                .replace(".", ",")
            )
        if data.get("pe_ratio_source") is not None:
            display["pe_ratio"] = f"{float(data['pe_ratio_source']):.2f}".replace(".", ",")
        if data.get("eps") is not None:
            display["eps"] = f"{float(data['eps']):.2f}".replace(".", ",")
        data["display_values"] = display
        record["data"] = data
        compact.append(record)
    return compact


def build_commentary_brief(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
    comparative_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the only context the commentary model is allowed to consume."""
    verification = verification or {}
    drivers, context = _documentary_evidence(evidence_pack)
    if comparative_analysis and comparative_analysis.get("metrics"):
        raw_comparative_drivers = [
            explanation
            for metric in comparative_analysis.get("metrics") or []
            for variance in metric.get("significant_variances") or []
            for explanation in variance.get("documented_explanations") or []
        ]
        comparative_drivers = {}
        for explanation in raw_comparative_drivers:
            references = tuple(
                source.get("reference")
                for source in explanation.get("sources") or []
                if source.get("reference")
            )
            key = (" ".join((explanation.get("statement") or "").split()), references)
            comparative_drivers.setdefault(key, explanation)
        drivers = list(comparative_drivers.values())
        # Keep non-causal report passages as documentary context. They enrich
        # the response when clearly labelled as context, while only the mapped
        # explanations above may justify a causal statement.
    conflicts = [
        {
            "subject": conflict.get("subject"),
            "fiscal_year": conflict.get("fiscal_year"),
            "resolution": conflict.get("resolution"),
            "selected_fact_id": conflict.get("selected_fact_id"),
        }
        for conflict in evidence_pack.get("conflicts") or []
    ]
    candidates = [
        {
            "reference": _source_reference(source),
            "candidate_for": source.get("candidate_for"),
            "candidate_year": source.get("candidate_year"),
            "status": "candidate",
        }
        for source in evidence_pack.get("candidate_sources") or []
    ]
    missing = verification.get("missing_requirements") or {
        "financial": evidence_pack.get("missing_information") or [],
        "documentary": [],
        "external": [],
    }
    return {
        "version": "1.0",
        "objective": " ".join((question or "").split()),
        "detail_level": commentary_detail_level(question),
        "verified_facts": _usable_facts(evidence_pack),
        "validated_calculations": list(
            evidence_pack.get("calculation_records")
            or evidence_pack.get("calculations")
            or []
        ),
        "comparative_analysis": _compact_comparative_analysis(
            comparative_analysis or {}
        ),
        "documented_drivers": drivers,
        "documentary_context": context,
        "external_evidence": _compact_external_evidence(evidence_pack),
        "conflicts": conflicts,
        "missing_information": missing,
        "candidate_references": candidates,
        "verification": {
            "status": verification.get("status"),
            "coverage": verification.get("coverage", evidence_pack.get("coverage")),
            "confidence": verification.get("confidence"),
        },
    }


def _compact_comparative_analysis(analysis: dict[str, Any]) -> dict[str, Any]:
    """Keep only synthesis-ready comparisons, without duplicated raw series."""
    if not analysis:
        return {}
    metrics = []
    for metric in analysis.get("metrics") or []:
        trend = metric.get("trend") or {}
        metrics.append({
            "metric": metric.get("metric"),
            "label": metric.get("label"),
            "trend": {
                "direction": trend.get("direction"),
                "high": trend.get("high"),
                "low": trend.get("low"),
                "turning_points": trend.get("turning_points") or [],
                "total_change": trend.get("total_change"),
                "cagr": trend.get("cagr"),
            } if trend else None,
            "significant_variances": [
                {
                    "start_year": item.get("start_year"),
                    "end_year": item.get("end_year"),
                    "direction": item.get("direction"),
                    "display_change": item.get("display_change"),
                    "display_absolute_change": item.get("display_absolute_change"),
                    "has_documented_explanation": bool(
                        item.get("documented_explanations")
                    ),
                }
                for item in metric.get("significant_variances") or []
            ],
        })
    return {
        "comparison_type": analysis.get("comparison_type"),
        "status": analysis.get("status"),
        "periods": analysis.get("periods") or [],
        "metrics": metrics,
        "missing_explanations": (
            analysis.get("missing_explanations") or []
            if analysis.get("explanation_requested") else []
        ),
        "limitations": analysis.get("limitations") or [],
        "targeted_search_count": analysis.get("executed_search_count", 0),
    }


def _format_value(fact: dict[str, Any]) -> str:
    value = fact.get("value")
    if value is None:
        return "valeur indisponible"
    if fact.get("unit") == "percent":
        return f"{float(value):.2f} %".replace(".", ",")
    currency = fact.get("currency") or fact.get("unit") or ""
    if abs(float(value)) >= 1_000_000:
        amount = f"{float(value) / 1_000_000:,.1f}".replace(",", " ").replace(".", ",")
        return f"{amount} M {currency}".strip()
    return f"{float(value):,.2f} {currency}".replace(",", " ").replace(".", ",").strip()


def deterministic_commentary(brief: dict[str, Any]) -> str:
    """Safe fallback that presents evidence without adding an explanation."""
    facts = brief.get("verified_facts") or []
    calculations = brief.get("validated_calculations") or []
    drivers = brief.get("documented_drivers") or []
    context = brief.get("documentary_context") or []
    external = brief.get("external_evidence") or []
    comparative = brief.get("comparative_analysis") or {}
    lines = ["**Commentaire financier vérifié**", ""]

    if comparative.get("metrics"):
        metrics = comparative["metrics"]
        detailed = brief.get("detail_level") == "detailed"
        periods = comparative.get("periods") or []
        if detailed:
            lines.extend([
                "**Lecture d'ensemble**",
                _comparative_overview(metrics, periods),
                "",
                "**Analyse par indicateur**",
            ])
        else:
            lines.append("**Synthèse comparative**")
        for metric in metrics:
            trend = metric.get("trend") or {}
            total = trend.get("total_change") or {}
            cagr = trend.get("cagr") or {}
            prefix = "" if detailed else "- "
            sentence = (
                f"{prefix}**{metric.get('label') or metric.get('metric')}** suit une tendance "
                f"**{trend.get('direction', 'non déterminée')}**"
            )
            if total.get("start_year") is not None:
                sentence += (
                    f" entre {total['start_year']} et {total['end_year']}, avec une "
                    f"variation de **{total.get('display_change')}**"
                )
            if cagr.get("display_value"):
                sentence += f" et un CAGR de **{cagr['display_value']}**"
            high, low = trend.get("high") or {}, trend.get("low") or {}
            if high and low:
                sentence += (
                    f". Le point haut est {high.get('year')} ({high.get('display_value')}) "
                    f"et le point bas {low.get('year')} ({low.get('display_value')})"
                )
            if detailed:
                variances = metric.get("significant_variances") or []
                if variances:
                    movements = [
                        f"{item.get('start_year')}-{item.get('end_year')} "
                        f"({item.get('display_change')})"
                        for item in variances
                        if item.get("display_change")
                    ]
                    if movements:
                        sentence += ". Les ruptures les plus marquées concernent " + ", ".join(movements)
            lines.append(sentence + ".")

        if detailed:
            lines.extend([
                "",
                "**Mise en perspective**",
                _comparative_perspective(metrics, periods),
            ])

        if drivers:
            lines.extend(["", "**Facteurs explicitement documentés**"])
            for item in drivers:
                reference = next(
                    (source.get("reference") for source in item.get("sources") or [] if source.get("reference")),
                    None,
                )
                citation = f" **{reference}**" if reference else ""
                lines.append(f"- {item['statement']}{citation}")
        missing_explanations = comparative.get("missing_explanations") or []
        if missing_explanations:
            lines.extend([
                "",
                "Les variations signalées sans facteur associé sont calculées et vérifiées, "
                "mais leur cause n'est pas établie par les preuves récupérées.",
            ])
        if external:
            lines.extend(["", "**Données boursières observées**"])
            for item in external:
                data = item.get("data") or {}
                display = data.get("display_values") or {}
                values = []
                if display.get("market_cap"):
                    values.append(f"capitalisation **{display['market_cap']}**")
                if display.get("price"):
                    values.append(f"cours **{display['price']}**")
                if display.get("pe_ratio"):
                    values.append(f"PER **{display['pe_ratio']}**")
                source = data.get("source") or "source externe"
                source_url = data.get("source_url")
                source_label = f"{source} ({source_url})" if source_url else source
                scraped_at = data.get("scraped_at")
                timestamp = f", relevé du {scraped_at}" if scraped_at else ""
                if values:
                    lines.append(f"- {', '.join(values)}. Source : {source_label}{timestamp}.")
        if detailed:
            lines.extend([
                "",
                "**Conclusion**",
                _comparative_conclusion(metrics, periods),
            ])
        return "\n".join(lines)

    if facts:
        lines.append("**Performances observées**")
        for fact in facts:
            references = [
                source.get("reference") for source in fact.get("sources") or []
                if source.get("reference")
            ]
            citation = f" selon **{references[0]}**" if references else ""
            lines.append(
                f"- {fact['label']} en {fact['fiscal_year']} : "
                f"**{_format_value(fact)}**{citation}."
            )
    else:
        lines.append("Aucun KPI vérifié n'est disponible pour produire un commentaire chiffré.")

    if calculations:
        lines.extend(["", "**Évolutions calculées par le système**"])
        for calculation in calculations:
            if isinstance(calculation, dict):
                lines.append(
                    f"- {calculation.get('label')} : "
                    f"{CALCULATION_LABELS.get(calculation.get('calculation'), calculation.get('calculation'))} "
                    f"de {calculation.get('start_year')} à {calculation.get('end_year')} = "
                    f"**{calculation.get('display_value')}**."
                )
            else:
                lines.append(f"- {calculation}")

    if drivers:
        lines.extend(["", "**Facteurs explicitement documentés**"])
        for item in drivers:
            reference = next(
                (source.get("reference") for source in item.get("sources") or [] if source.get("reference")),
                None,
            )
            citation = f" **{reference}**" if reference else ""
            lines.append(f"- {item['statement']}{citation}")
    elif context:
        lines.extend([
            "",
            "Les rapports contiennent des éléments de contexte, mais aucune preuve récupérée "
            "ne permet d'attribuer directement les variations observées à une cause précise.",
        ])

    missing = brief.get("missing_information") or {}
    candidates = brief.get("candidate_references") or []
    if any(missing.values()) or candidates or brief.get("conflicts"):
        lines.extend(["", "**Limites et points d'attention**"])
        financial = missing.get("financial") or []
        if financial:
            labels = ", ".join(
                f"{METRIC_LABELS.get(item.get('subject'), item.get('subject'))} {item.get('fiscal_year')}"
                for item in financial
            )
            lines.append(f"- Données validées manquantes : {labels}.")
        if brief.get("conflicts"):
            lines.append("- Des valeurs contradictoires restent signalées dans les preuves.")
        for candidate in candidates[:3]:
            if candidate.get("reference"):
                lines.append(f"- **{candidate['reference']}** : référence candidate à vérifier.")

    return "\n".join(lines)


def _comparative_overview(metrics: list[dict[str, Any]], periods: list[int]) -> str:
    """Build a grounded cross-metric opening without introducing causes."""
    period_text = (
        f"Entre {min(periods)} et {max(periods)}, " if periods else "Sur la période analysée, "
    )
    revenue = next((item for item in metrics if item.get("metric") == "revenue"), None)
    volatile = [
        item.get("label") or item.get("metric")
        for item in metrics
        if (item.get("trend") or {}).get("direction") == "volatile"
    ]
    parts = []
    if revenue:
        total = ((revenue.get("trend") or {}).get("total_change") or {})
        if total.get("display_change"):
            parts.append(
                f"le chiffre d'affaires affiche une progression cumulée "
                f"de **{total['display_change']}**"
            )
    if volatile:
        parts.append(
            "la trajectoire de " + ", ".join(volatile) + " demeure plus irrégulière"
        )
    if not parts:
        return period_text + "les indicateurs présentent des trajectoires différenciées."
    return period_text + ". En parallèle, ".join(parts) + "."


def _comparative_perspective(metrics: list[dict[str, Any]], periods: list[int]) -> str:
    revenue = next((item for item in metrics if item.get("metric") == "revenue"), None)
    profitability = [
        item for item in metrics
        if item.get("metric") in {"operating_margin", "net_margin", "ebitda_margin", "roe", "roa"}
    ]
    declining = [
        item.get("label") or item.get("metric")
        for item in profitability
        if (((item.get("trend") or {}).get("total_change") or {}).get("direction") == "baisse")
    ]
    revenue_rising = (
        (((revenue or {}).get("trend") or {}).get("total_change") or {}).get("direction")
        == "hausse"
    )
    if revenue_rising and declining:
        declining_text = _join_financial_labels(declining)
        return (
            "La progression de l'activité ne s'accompagne pas d'une amélioration équivalente "
            f"de {declining_text} sur l'ensemble de la période. Cette divergence est un "
            "constat chiffré; elle ne permet pas, à elle seule, d'en déterminer les causes."
        )
    return (
        "Les indicateurs doivent être lus conjointement: la dynamique d'activité, le résultat "
        "et les ratios de rentabilité n'évoluent pas nécessairement au même rythme."
    )


def _comparative_conclusion(metrics: list[dict[str, Any]], periods: list[int]) -> str:
    end_year = max(periods) if periods else None
    recovering = []
    for metric in metrics:
        variances = metric.get("significant_variances") or []
        if any(
            item.get("end_year") == end_year and item.get("direction") == "hausse"
            for item in variances
        ):
            recovering.append(metric.get("label") or metric.get("metric"))
    if recovering and end_year:
        return (
            f"L'exercice {end_year} marque un redressement de {_join_financial_labels(recovering)}. "
            "Ce rebond améliore la fin de période, sans effacer la volatilité observée sur "
            "l'ensemble de l'historique."
        )
    return (
        "Le profil d'ensemble combine des évolutions contrastées. Les tendances calculées sont "
        "établies, mais leur interprétation causale nécessite des commentaires documentaires explicites."
    )


def _join_financial_labels(labels: list[str]) -> str:
    rendered = []
    for label in labels:
        lowered = (label or "").lower()
        article = "du" if lowered in {"roe", "roa"} else "de la"
        rendered.append(f"{article} {label}")
    if len(rendered) < 2:
        return rendered[0] if rendered else "la rentabilité"
    return ", ".join(rendered[:-1]) + " et " + rendered[-1]


def _normalized_numbers(value: str) -> set[str]:
    normalized = set()
    for token in _NUMBER_RE.findall(value or ""):
        compact = token.replace("\u00a0", "").replace(" ", "").replace(",", ".")
        try:
            normalized.add(f"{float(compact):.8g}")
        except ValueError:
            continue
    return normalized


def _numeric_tokens(value: str) -> list[tuple[float, int]]:
    tokens = []
    for token in _NUMBER_RE.findall(value or ""):
        compact = token.replace("\u00a0", "").replace(" ", "").replace(",", ".")
        try:
            decimals = len(compact.rsplit(".", 1)[1]) if "." in compact else 0
            tokens.append((float(compact), decimals))
        except ValueError:
            continue
    return tokens


def _numbers_are_grounded(answer: str, brief: dict[str, Any]) -> bool:
    allowed = [value for value, _ in _numeric_tokens(json.dumps(brief, ensure_ascii=False))]
    for match in _NUMBER_RE.finditer(answer or ""):
        compact = match.group(0).replace("\u00a0", "").replace(" ", "").replace(",", ".")
        try:
            value = float(compact)
        except ValueError:
            continue
        decimals = len(compact.rsplit(".", 1)[1]) if "." in compact else 0
        # A displayed rounding is allowed only when it maps to an existing raw
        # or display value. At two decimals the match remains effectively exact;
        # at one/zero decimal it accepts ordinary financial presentation rounding.
        tolerance = (0.5 * (10 ** -decimals)) + 1e-9
        if any(abs(value - candidate) <= tolerance for candidate in allowed):
            continue
        # French financial prose naturally writes "baisse de 24,65 %" for a
        # stored signed variation of -24,65 %. Accept the magnitude only when
        # an explicit decline term immediately precedes it; a fabricated sign
        # reversal such as "hausse de 24,65 %" remains rejected.
        prefix = answer[max(0, match.start() - 45):match.start()]
        if (
            value >= 0
            and _DECLINE_CONTEXT_RE.search(prefix)
            and any(abs(value - abs(candidate)) <= tolerance for candidate in allowed if candidate < 0)
        ):
            continue
        return False
    return True


def _known_references(brief: dict[str, Any]) -> set[tuple[str, str]]:
    known = set()
    groups = []
    for fact in brief.get("verified_facts") or []:
        groups.extend(fact.get("sources") or [])
    for item in (brief.get("documented_drivers") or []) + (brief.get("documentary_context") or []):
        groups.extend(item.get("sources") or [])
    groups.extend(brief.get("candidate_references") or [])
    for source in groups:
        reference = source.get("reference") or ""
        match = re.search(r"(.+?),\s*page\s*(\d+)$", reference, re.I)
        if match:
            known.add((_normalize_document_label(match.group(1)), match.group(2)))
    return known


def _normalize_document_label(value: str) -> str:
    value = re.sub(r"[*_`\[\]()]+", " ", value or "")
    return " ".join(value.lower().split()).strip(" ,.;:")


def _commentary_grounding_issues(answer: str, brief: dict[str, Any]) -> list[str]:
    issues = []
    if not answer.strip():
        return ["empty_answer"]
    if not _numbers_are_grounded(answer, brief):
        issues.append("unsupported_number")
    causal_text = _CALCULATION_SUPPORT_RE.sub("", answer or "")
    if _CAUSAL_OUTPUT_RE.search(causal_text) and not brief.get("documented_drivers"):
        issues.append("unsupported_causality")
    for paragraph in re.split(r"\n\s*\n", answer or ""):
        causal_paragraph = _CALCULATION_SUPPORT_RE.sub("", paragraph)
        if _CAUSAL_OUTPUT_RE.search(causal_paragraph) and not _REFERENCE_RE.search(paragraph):
            issues.append("uncited_causal_claim")
        if _DOCUMENTED_CLAIM_RE.search(paragraph) and not _REFERENCE_RE.search(paragraph):
            issues.append("uncited_documented_claim")
    if _SPECULATIVE_DRIVER_RE.search(answer):
        issues.append("speculative_driver")
    for item in brief.get("external_evidence") or []:
        data = item.get("data") or {}
        lowered = (answer or "").lower()
        if data.get("source") and str(data["source"]).lower() not in lowered:
            issues.append("missing_external_source")
        if data.get("source_url") and str(data["source_url"]).lower() not in lowered:
            issues.append("missing_external_url")
        retrieved_date = str(data.get("scraped_at") or "")[:10]
        if retrieved_date and retrieved_date not in answer:
            issues.append("missing_external_timestamp")
    known_references = _known_references(brief)
    for match in _REFERENCE_RE.finditer(answer):
        full = match.group(0)
        document = re.sub(r",?\s*(?:p\.?|page)\s*\d+\s*$", "", full, flags=re.I)
        key = (_normalize_document_label(document), match.group(1))
        if key not in known_references:
            issues.append("unknown_reference")
    return list(dict.fromkeys(issues))


def _commentary_is_grounded(answer: str, brief: dict[str, Any]) -> bool:
    return not _commentary_grounding_issues(answer, brief)


def _remove_speculative_sentences(answer: str) -> str:
    """Drop isolated speculative conclusions while preserving grounded prose."""
    parts = re.split(r"(?<=[.!?])(?=\s|$)", answer or "")
    kept = [part for part in parts if not _SPECULATIVE_DRIVER_RE.search(part)]
    return "".join(kept).strip()


def generate_financial_commentary(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
    comparative_analysis: dict[str, Any] | None = None,
    *,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate one grounded commentary and expose its auditable brief."""
    brief = build_commentary_brief(
        question,
        evidence_pack,
        verification,
        comparative_analysis,
    )
    fallback = deterministic_commentary(brief)
    prompt = render_prompt(
        "financial_commentary",
        DETAIL_LEVEL=brief["detail_level"],
        COMMENTARY_BRIEF=json.dumps(brief, ensure_ascii=False),
    )
    token_budget = {"executive": 700, "standard": 1600, "detailed": 2800}[brief["detail_level"]]
    try:
        call = chat(
            [{"role": "user", "content": prompt}],
            purpose="commentary",
            max_tokens=token_budget,
            temperature=0,
        )
        if llm_trace is not None:
            llm_trace.append(call.trace())
        guard_issues = _commentary_grounding_issues(call.content, brief)
        # A model may append one generic speculative sentence after an otherwise
        # fully grounded analysis (for example an unsupported remark about cost
        # management). Remove only that sentence and validate the complete text
        # again instead of discarding several useful grounded paragraphs.
        if guard_issues and set(guard_issues) == {"speculative_driver"}:
            sanitized = _remove_speculative_sentences(call.content)
            sanitized_comparative = brief.get("comparative_analysis") or {}
            if sanitized_comparative.get("metrics") and "**Conclusion**" not in sanitized:
                sanitized += (
                    "\n\n**Conclusion**\n"
                    + _comparative_conclusion(
                        sanitized_comparative["metrics"],
                        sanitized_comparative.get("periods") or [],
                    )
                )
            sanitized_issues = _commentary_grounding_issues(sanitized, brief)
            if sanitized and not sanitized_issues:
                return {
                    "answer": sanitized,
                    "brief": brief,
                    "detail_level": brief["detail_level"],
                    "mode": "llm_grounded_sanitized",
                    "guard_issues": guard_issues,
                }
        if guard_issues:
            return {
                "answer": fallback,
                "brief": brief,
                "detail_level": brief["detail_level"],
                "mode": "deterministic_guard_fallback",
                "guard_issues": guard_issues,
            }
        return {
            "answer": call.content.strip(),
            "brief": brief,
            "detail_level": brief["detail_level"],
            "mode": "llm_grounded",
        }
    except (LLMProviderError, KeyError, TypeError, ValueError):
        return {
            "answer": fallback,
            "brief": brief,
            "detail_level": brief["detail_level"],
            "mode": "deterministic_provider_fallback",
        }
