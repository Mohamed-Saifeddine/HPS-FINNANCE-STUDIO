"""Deterministic normalization of financial-analysis questions.

The normalizer does not retrieve documents and does not call an LLM. It turns
the user's wording into requirements that can be checked against an LLM plan.
"""

import re
import unicodedata
from typing import Any

from documents.models import FinancialMetric
from documents.services.agent.analysis_workflow import (
    MARKET_KEYWORDS,
    MARKET_METRICS,
    QUALITATIVE_KEYWORDS,
    _extract_metrics,
)
from documents.services.agent.quantitative_workflow import (
    VALUATION_KEYWORDS,
    extract_latest_year_count,
)
from documents.services.agent.management_claim_verification import (
    should_verify_management_claim,
)
from documents.services.agent.narrative_consistency import (
    should_compare_narratives,
)
from documents.services.agent.outlook_verification import (
    has_outlook_subject,
    should_verify_outlook,
)
from documents.services.agent.financial_report_generator import (
    should_generate_financial_report,
)


_RANGE_RE = re.compile(
    r"(?:entre|de|du|between|from|"
    r"couvrant(?:\s+(?:les?|la))?(?:\s+(?:exercices?|p[ée]riode))?|"
    r"sur\s+(?:la\s+)?p[ée]riode(?:\s+de)?|(?:les?\s+)?exercices?)"
    r"\s*((?:19|20)\d{2})\s*"
    r"(?:et|and|a|à|au|to|[-–])\s*((?:19|20)\d{2})",
    re.I,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_RELATIONS = (
    ("influence", re.compile(r"influenc|impact|affect|contribu", re.I)),
    (
        "causality",
        re.compile(
            r"cause|causal|pourquoi|expliqu\w*\s+(?:comment|pourquoi)",
            re.I,
        ),
    ),
    ("correlation", re.compile(r"corr[ée]lation|relation|lien", re.I)),
    ("comparison", re.compile(r"compar|versus|\bvs\b", re.I)),
    ("trend", re.compile(r"[ée]volution|tendance|croissance|variation|cagr", re.I)),
)
_CONCEPTS = (
    ("acquisition", re.compile(r"acquisition|fusion|croissance\s+externe|m\s*&\s*a", re.I)),
    ("international_expansion", re.compile(r"international|expansion|implantation|g[ée]ograph", re.I)),
    ("risk", re.compile(r"risqu", re.I)),
    ("strategy", re.compile(r"strat[ée]gi", re.I)),
    ("esg", re.compile(r"\brse\b|\besg\b|durabilit|environnement", re.I)),
    ("innovation", re.compile(r"power\s*card|innovation|recherche\s*(?:et|&)\s*d[ée]veloppement|\br\s*&\s*d\b", re.I)),
    ("saas", re.compile(r"\bsaas\b|revenu\w*\s+r[ée]current", re.I)),
    ("cybersecurity", re.compile(r"cyber|s[ée]curit[ée]|continuit[ée]\s+d.activit[ée]", re.I)),
)
_CHART_TYPES = (
    ("bar_horizontal", re.compile(r"barres?\s+horizontales?|horizontal\s+bars?", re.I)),
    ("line", re.compile(
        r"\bcourbes?\b|\bgraphiques?\s+en\s+lignes?\b|\blines?\s+charts?\b",
        re.I,
    )),
    ("pie", re.compile(r"\b(?:camemberts?|pie)\b", re.I)),
    ("area", re.compile(r"\b(?:aires?|area)\b", re.I)),
    ("bar", re.compile(r"\b(?:barres?|histogrammes?|bars?)\b", re.I)),
)
_COLORS = (
    ("rouge", re.compile(r"\b(?:rouges?|red)\b", re.I)),
    ("bleu", re.compile(r"\b(?:bleus?|bleues?|blue)\b", re.I)),
    ("vert", re.compile(r"\b(?:verts?|vertes?|green)\b", re.I)),
    ("orange", re.compile(r"\b(?:oranges?|orange)\b", re.I)),
    ("violet", re.compile(r"\b(?:violets?|violettes?|purple)\b", re.I)),
    ("gris", re.compile(r"\b(?:gris|grise|grises|gray|grey)\b", re.I)),
    ("noir", re.compile(r"\b(?:noirs?|noires?|black)\b", re.I)),
    ("jaune", re.compile(r"\b(?:jaunes?|yellow)\b", re.I)),
    ("turquoise", re.compile(r"\b(?:turquoises?|teal)\b", re.I)),
)
_CHART_RE = re.compile(
    r"graphique|graphe|diagramme|visualis|chart|courbe|barre|histogramme|"
    r"camembert|\bpie\b|\baire\b|\barea\b",
    re.I,
)
_GENERIC_PROFITABILITY_RE = re.compile(r"rentabilit[ée]|profitabilit", re.I)
_GENERIC_FINANCIAL_PERFORMANCE_RE = re.compile(
    r"performances?\s+financi\w*|situation\s+financi\w*|"
    r"analyse\s+financi\w*\s+(?:globale|compl[èe]te|comparative)",
    re.I,
)
_EXECUTIVE_FINANCIAL_METRICS = (
    "revenue",
    "net_income",
    "operating_margin",
    "roe",
)


def _ascii_fold(value: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKD", value)
        if not unicodedata.combining(char)
    )


class QueryNormalizer:
    def normalize(self, question: str) -> dict[str, Any]:
        original = " ".join((question or "").split())
        metrics = _extract_metrics(original)
        requires_report_generation = should_generate_financial_report(original)
        if not metrics and (
            _GENERIC_FINANCIAL_PERFORMANCE_RE.search(original)
            or requires_report_generation
        ):
            # A broad executive request still needs a finite, auditable KPI
            # contract. These four indicators cover activity, earnings,
            # operating profitability and return on equity without asking an
            # LLM to invent what "performance financière" means each time.
            metrics.extend(_EXECUTIVE_FINANCIAL_METRICS)
        if _GENERIC_PROFITABILITY_RE.search(original) and not {
            "roe", "roa", "net_margin", "operating_margin", "ebitda_margin"
        }.intersection(metrics):
            metrics.extend(["net_margin", "roe", "roa"])
        metrics = list(dict.fromkeys(metrics))

        market_metrics = [
            key for key, pattern, _label in MARKET_METRICS if pattern.search(original)
        ]
        requires_market = bool(MARKET_KEYWORDS.search(original))
        if requires_market and not market_metrics:
            market_metrics = ["price"]

        years, latest_count = self._extract_years(original, metrics)
        relation_type = next(
            (name for name, pattern in _RELATIONS if pattern.search(original)), None
        )
        concepts = [name for name, pattern in _CONCEPTS if pattern.search(original)]
        chart = self._extract_chart(original)
        requires_claim_verification = should_verify_management_claim(original)
        requires_narrative_consistency = should_compare_narratives(original)
        requires_outlook_verification = should_verify_outlook(original)
        has_outlook = has_outlook_subject(original)
        relation_needs_documents = relation_type in {
            "influence", "causality", "correlation"
        } and not (requires_market and metrics and not concepts)
        requires_documentary = bool(
            concepts
            or QUALITATIVE_KEYWORDS.search(original)
            or relation_needs_documents
            or requires_claim_verification
            or requires_narrative_consistency
            or requires_outlook_verification
            or has_outlook
        )

        return {
            "original_query": original,
            "search_query": _ascii_fold(original.lower()),
            "metrics": metrics,
            "market_metrics": list(dict.fromkeys(market_metrics)),
            "years": years,
            "latest_year_count": latest_count,
            "concepts": concepts,
            "relation_type": relation_type,
            "requires_financial_data": bool(metrics),
            "requires_documentary_data": requires_documentary,
            "requires_market_data": requires_market,
            "requires_valuation": bool(VALUATION_KEYWORDS.search(original)),
            "requires_chart": chart is not None,
            "requires_claim_verification": requires_claim_verification,
            "requires_narrative_consistency": requires_narrative_consistency,
            "requires_outlook_verification": requires_outlook_verification,
            "requires_report_generation": requires_report_generation,
            "chart": chart,
        }

    def _extract_years(self, question: str, metrics: list[str]):
        match = _RANGE_RE.search(question)
        if match:
            first, last = map(int, match.groups())
            if first <= last and last - first <= 30:
                return list(range(first, last + 1)), None

        explicit = list(dict.fromkeys(int(year) for year in _YEAR_RE.findall(question)))
        if explicit:
            return explicit, None

        count = extract_latest_year_count(question)
        if count is None:
            return [], None
        if not 1 <= count <= 20:
            return [], None
        metric = metrics[0] if metrics else None
        if not metric:
            return [], count
        latest = (
            FinancialMetric.objects.filter(metric_name=metric, reliable=True)
            .order_by("-year")
            .values_list("year", flat=True)
            .first()
        )
        if latest is None:
            return [], count
        return list(range(latest - count + 1, latest + 1)), count

    @staticmethod
    def _extract_chart(question: str):
        if not _CHART_RE.search(question):
            return None
        chart_type = next(
            (name for name, pattern in _CHART_TYPES if pattern.search(question)), None
        )
        colors = [name for name, pattern in _COLORS if pattern.search(question)]
        return {
            "chart_type": chart_type,
            "colors": colors,
            "color": colors[0] if colors else None,
        }


def normalize_query(question: str) -> dict[str, Any]:
    return QueryNormalizer().normalize(question)
