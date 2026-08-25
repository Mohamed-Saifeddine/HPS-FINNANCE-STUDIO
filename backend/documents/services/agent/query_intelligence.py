"""Deterministic query understanding before routing and retrieval."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from documents.services.agent.query_normalizer import normalize_query


_APOSTROPHES = str.maketrans({
    "’": "'", "‘": "'", "`": "'", "´": "'",
    "\u00a0": " ", "\u202f": " ",
})
_PROTECTED_TERMS = {
    "hps", "ca", "ebit", "ebitda", "roe", "roa", "per", "eps",
    "powercard", "qdrant", "saas", "esg", "rse", "net", "nette",
    "brut", "brute", "opérationnel", "opérationnelle",
    # Valid French inflections must not be fuzzily collapsed to the masculine
    # singular ("performances financières" -> "performances financier").
    "financier", "financiere", "financiers", "financieres",
}
_DOMAIN_WORDS = (
    "affaires", "actifs", "acquisition", "boursière", "capitalisation",
    "capitaux", "chiffre", "comparaison", "corrélation", "dette",
    "dividende", "endettement", "exploitation", "financier", "flux",
    "graphe", "graphique", "internationale", "marge", "passifs",
    "rentabilité", "résultat", "risques", "stratégie", "trésorerie",
    "valorisation",
)
_PHRASE_CORRECTIONS = (
    (
        re.compile(
            r"\bchi(?:f|ff)(?:re|res)?\s*d?\s*'?\s*a?f+air(?:e|es)?\b",
            re.I,
        ),
        "chiffre d'affaires",
    ),
    (re.compile(r"\bcapitaux\s+propre\b", re.I), "capitaux propres"),
    (re.compile(r"\br[ée]sultat\s+net+e?\b", re.I), "résultat net"),
    (re.compile(r"\bdette\s+net+e?\b", re.I), "dette nette"),
    (re.compile(r"\bmarge\s+net+e?\b", re.I), "marge nette"),
)
_WORD_RE = re.compile(r"(?u)\b[^\W\d_][^\W\d_'-]*\b")

_ENTITIES = {
    "companies": (("HPS", re.compile(r"\bHPS\b", re.I)),),
    "products": (
        ("PowerCARD", re.compile(r"\bpower\s*card\b", re.I)),
        ("PowerCARD-SaaS", re.compile(r"\bpowercard[- ]?saas\b", re.I)),
    ),
    "regions": (
        ("Afrique", re.compile(r"\bafrique|africa\b", re.I)),
        ("Europe", re.compile(r"\beurope\b", re.I)),
        ("Moyen-Orient", re.compile(r"\bmoyen[- ]orient|middle east\b", re.I)),
        ("Amériques", re.compile(r"\bam[ée]riques?|americas?\b", re.I)),
        ("Asie", re.compile(r"\basie|asia\b", re.I)),
        ("Maroc", re.compile(r"\bmaroc|morocco\b", re.I)),
    ),
}


def _fold(value: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKD", value.casefold())
        if not unicodedata.combining(char)
    )


def _clean_query(question: str) -> str:
    text = unicodedata.normalize("NFKC", question or "").translate(_APOSTROPHES)
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,;:.!?])", r"\1", text)
    return text.strip()


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _correct_query(question: str) -> tuple[str, list[dict[str, Any]]]:
    corrected = _clean_query(question)
    corrections: list[dict[str, Any]] = []

    for pattern, replacement in _PHRASE_CORRECTIONS:
        def replace_phrase(match, replacement=replacement):
            original = match.group(0)
            if _fold(original) == _fold(replacement):
                return original
            corrections.append({
                "original": original,
                "corrected": replacement,
                "method": "financial_dictionary",
                "confidence": 1.0,
            })
            return _match_case(original, replacement)

        corrected = pattern.sub(replace_phrase, corrected)

    def replace_word(match):
        original = match.group(0)
        folded = _fold(original)
        if len(original) < 5 or folded in _PROTECTED_TERMS:
            return original
        candidate = process.extractOne(
            original,
            _DOMAIN_WORDS,
            scorer=fuzz.ratio,
            processor=_fold,
            score_cutoff=78,
        )
        if not candidate:
            return original
        replacement, score, _index = candidate
        distance = Levenshtein.distance(folded, _fold(replacement))
        max_distance = 1 if len(original) <= 5 else 2
        if (
            distance == 0
            or distance > max_distance
            or folded[:1] != _fold(replacement)[:1]
        ):
            return original
        corrections.append({
            "original": original,
            "corrected": replacement,
            "method": "rapidfuzz",
            "confidence": round(score / 100, 3),
        })
        return _match_case(original, replacement)

    return _WORD_RE.sub(replace_word, corrected), corrections


def _extract_entities(question: str, years: list[int]) -> dict[str, Any]:
    entities = {
        group: [name for name, pattern in definitions if pattern.search(question)]
        for group, definitions in _ENTITIES.items()
    }
    entities["years"] = years
    return entities


def _detect_ambiguities(question: str) -> list[dict[str, Any]]:
    ambiguities = []
    checks = (
        (
            "profit",
            re.compile(r"\bprofit|b[ée]n[ée]fice\b", re.I),
            re.compile(r"(?:profit|b[ée]n[ée]fice)\s+(?:net|brut|op[ée]rationnel|avant imp[ôo]ts)", re.I),
            ["résultat net", "résultat brut", "résultat d'exploitation", "résultat avant impôts"],
        ),
        (
            "marge",
            re.compile(r"\bmarge\b", re.I),
            re.compile(r"\bmarge\s+(?:nette|brute|op[ée]rationnelle|d'exploitation|ebitda)", re.I),
            ["marge nette", "marge brute", "marge opérationnelle", "marge EBITDA"],
        ),
        (
            "rentabilité",
            re.compile(r"\brentabilit[ée]\b", re.I),
            re.compile(r"\b(?:roe|roa|marge\s+(?:nette|op[ée]rationnelle|ebitda))\b", re.I),
            ["ROE", "ROA", "marge nette", "marge opérationnelle"],
        ),
        (
            "cash",
            re.compile(r"\bcash\b", re.I),
            re.compile(r"\bcash[- ]?flow\b|flux de tr[ée]sorerie|tr[ée]sorerie disponible", re.I),
            ["trésorerie disponible", "cash-flow opérationnel", "flux de trésorerie total"],
        ),
    )
    for term, generic, specific, choices in checks:
        if generic.search(question) and not specific.search(question):
            ambiguities.append({"term": term, "choices": choices})
    return ambiguities


def _classify_intent(
    requirements: dict[str, Any], entities: dict[str, Any]
) -> tuple[str, str]:
    streams = len(requirements.get("metrics", []))
    streams += int(bool(requirements.get("requires_documentary_data")))
    streams += int(bool(requirements.get("requires_market_data")))
    streams += int(bool(requirements.get("requires_valuation")))
    relation = requirements.get("relation_type")

    if requirements.get("requires_outlook_verification"):
        return "outlook_verification", "stategraph_multi_hop"
    if requirements.get("requires_report_generation"):
        return "financial_report_generation", "stategraph_multi_hop"
    if requirements.get("requires_claim_verification"):
        return "management_claim_verification", "stategraph_multi_hop"
    if requirements.get("requires_narrative_consistency"):
        return "narrative_consistency", "stategraph_multi_hop"
    if requirements.get("requires_chart"):
        return "chart_generation", "chart_workflow"
    # A valuation question remains a single deterministic tool call unless it
    # explicitly relates valuation to another financial/documentary stream.
    # Generic wording such as "explique les composants" is not a causal hop.
    if requirements.get("requires_valuation") and streams == 1:
        return "valuation_analysis", "valuation_workflow"
    if relation in {"influence", "causality", "correlation"} and streams >= 2:
        return "multi_hop_analysis", "stategraph_multi_hop"
    if requirements.get("requires_valuation"):
        return "valuation_analysis", "valuation_workflow"
    if requirements.get("requires_market_data") and not requirements.get("requires_financial_data"):
        return "market_analysis", "market_data"
    if requirements.get("requires_documentary_data") and not requirements.get("requires_financial_data"):
        return "document_analysis", "document_agent"
    if entities.get("products") or entities.get("regions"):
        return "document_analysis", "document_agent"
    if requirements.get("requires_financial_data"):
        if relation in {"comparison", "trend"} or len(requirements.get("years", [])) > 1:
            return "financial_comparison", "financial_workflow"
        return "kpi_lookup", "financial_workflow"
    return "general_analysis", "smart_router"


def _clarification_message(ambiguities: list[dict[str, Any]]) -> str:
    lines = ["J'ai besoin d'une précision avant de lancer l'analyse :", ""]
    for ambiguity in ambiguities:
        choices = ", ".join(ambiguity["choices"][:-1])
        choices += f" ou {ambiguity['choices'][-1]}"
        lines.append(f"- Par **{ambiguity['term']}**, souhaitez-vous dire {choices} ?")
    return "\n".join(lines)


def analyze_query(question: str, *, analysis_query: str | None = None) -> dict[str, Any]:
    """Return one auditable understanding contract for every user request."""
    cleaned = _clean_query(question)
    corrected, corrections = _correct_query(cleaned)
    normalized = _clean_query(analysis_query) if analysis_query is not None else corrected
    requirements = normalize_query(normalized)
    ambiguities = _detect_ambiguities(corrected)
    entities = _extract_entities(normalized, requirements["years"])
    intent, workflow = _classify_intent(requirements, entities)
    if ambiguities:
        intent, workflow = "clarification_required", "clarification"

    confidence = 1.0
    if corrections:
        confidence = min(item["confidence"] for item in corrections)
    if ambiguities:
        confidence = min(confidence, 0.5)
    elif intent == "general_analysis":
        confidence = min(confidence, 0.65)

    return {
        "original_query": question,
        "cleaned_query": cleaned,
        "corrected_query": corrected,
        "normalized_query": normalized,
        "search_query": requirements["search_query"],
        "metrics": requirements["metrics"],
        "entities": entities,
        "years": requirements["years"],
        "intent": intent,
        "recommended_workflow": workflow,
        "relation_type": requirements["relation_type"],
        "confidence": round(confidence, 3),
        "corrections": corrections,
        "ambiguities": ambiguities,
        "requires_clarification": bool(ambiguities),
        "clarification_message": _clarification_message(ambiguities) if ambiguities else None,
        "requirements": requirements,
        "context_inherited": analysis_query is not None and normalized != corrected,
    }
