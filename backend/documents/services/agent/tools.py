"""The four tools the financial-analyst agent can call.

Each tool is a plain Python function with a clear signature and a JSON-friendly
return value. The LLM *decides* which tool to call and with what arguments; the
tool *does* the actual work deterministically (DB query, arithmetic, plotting) —
so numbers are never invented by the model.

These functions are framework-agnostic; the LangGraph layer wraps them as
LangChain tools separately, keeping this module testable on its own.
"""

import json
import os
import re
import statistics
import unicodedata
import uuid
from pathlib import Path

import matplotlib
import requests

matplotlib.use("Agg")  # headless backend: render to file, no GUI window
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from django.conf import settings

from django.utils import timezone

from documents.models import FinancialMetric, MarketData
from documents.services.agent.kpi_extraction import quote_confirms_value
from documents.services.agent.prompt_registry import render_prompt
from documents.services.market_data import fetch_market_snapshot
from documents.services.ollama_config import get_ollama_base_url
from documents.services.retrieval import HybridRetriever

_retriever = HybridRetriever()


class FinancialSeriesResult(list):
    """Financial series plus retrieval candidates that were not validated.

    The list subclass preserves the existing public contract while allowing the
    evidence workflow to retain useful report/page references after a failed
    exact-figure extraction.
    """

    def __init__(self, values=(), *, candidate_sources=None):
        super().__init__(values)
        self.candidate_sources = list(candidate_sources or [])

CHARTS_DIR = Path(settings.BASE_DIR).parent / "data" / "charts"

OLLAMA_BASE_URL = get_ollama_base_url()
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
EXTRACTION_MODEL = "qwen3.5:9b"

# Human-readable label per document type, for citations the user can verify.
_TYPE_LABEL = {
    "annual_report": "Rapport Annuel",
    "interim_report": "Rapport Semestriel",
    "esg_report": "Rapport ESG",
    "quarterly_release": "Communiqué Trimestriel",
    "earnings_presentation": "Présentation Résultats",
    "proxy_form": "Formulaire de vote",
}


def _source_label(document_type, year):
    return f"{_TYPE_LABEL.get(document_type, 'Document')} {year}"


# --------------------------------------------------------------------------- #
# 1. retriever_tool — qualitative / narrative questions (text in the reports)
# --------------------------------------------------------------------------- #
def retriever_tool(query, years=None, document_types=None, language=None, top_k=5):
    """Search the reports for passages relevant to a natural-language query.

    Use for qualitative questions: strategy, risks, management commentary, ESG.
    Returns a list of {text, document_id, year, page, score} with sources.
    """
    # Use the advanced retriever (Query Fusion + cross-encoder rerank + MMR):
    # it lifts blind top-5 retrieval from ~56% to ~89% vs the plain hybrid search.
    hits = _retriever.search_advanced(
        query=query, top_k=top_k, years=years, document_types=document_types, language=language
    )
    return [
        {
            # Cap each passage so several structured tables don't blow up the
            # context and truncate the agent's final answer.
            "text": h["content_text"][:1500],
            "source": _source_label(h["document_type"], h["year"]),
            "document_id": h["document_id"],
            "year": h["year"],
            "page": h["page_number"],
            "section": h.get("section") or None,
            # 1-based retrieval rank, not a fabricated percentage: RRF/rerank
            # scores aren't on a stable 0-1 scale we could honestly present as
            # "X% relevant", but "this was the top match" is a real, verifiable fact.
            "rank": rank,
        }
        for rank, h in enumerate(hits, start=1)
    ]


# Section types that hold the actual financial statements (income / balance / cash).
_FINANCIAL_SECTIONS = ["income_statement", "balance_sheet", "cash_flow", "key_figures"]


def _as_source(h, rank=None):
    """Shape a raw retriever hit into the compact, citable form the agents consume."""
    return {
        # Cap each passage so several structured tables don't blow up the context.
        "text": h["content_text"][:1500],
        "source": _source_label(h["document_type"], h["year"]),
        "document_id": h["document_id"],
        "year": h["year"],
        "page": h["page_number"],
        "section": h.get("section") or None,
        "rank": rank,
    }


def financial_context_tool(query, years=None, top_k=5):
    """Advanced retrieval (fusion + rerank + MMR) restricted to financial-statement
    sections. The benchmark showed this wins decisively on quantitative precision
    (P@1 74.5% -> 87.3%, P@3 -> 100%), so the Financial Agent uses it to pull the
    exact passage behind a figure — cited and auditable.
    """
    hits = _retriever.search_advanced(
        query=query, top_k=top_k, years=years, section_types=_FINANCIAL_SECTIONS
    )
    return [_as_source(h, rank=i) for i, h in enumerate(hits, start=1)]


def document_context_tool(query, years=None, language=None, top_k=5):
    """Plain hybrid retrieval across all sections. The benchmark showed the advanced
    pipeline over-fuses across years on qualitative topics (strategy/risk/ESG are
    discussed every year) and loses the right report, so the Document Agent uses the
    plain hybrid search here.
    """
    hits = _retriever.search(query=query, top_k=top_k, years=years, language=language)
    return [_as_source(h, rank=i) for i, h in enumerate(hits, start=1)]


# --------------------------------------------------------------------------- #
# 2. kpi_tool — exact financial figures (structured, no hallucination)
# --------------------------------------------------------------------------- #
def kpi_tool(metric_name, years=None):
    """Fetch exact financial indicator values from the structured KPI store.

    metric_name: one of revenue, net_income, ebitda, ebit, assets, liabilities,
                 equity, cash_flow, roe, roa, operating_margin.
    years: optional list of years to restrict to (e.g. [2019, 2024]).
    Returns ONE authoritative value per year as a list of
    {year, value, unit, document_id, page}.

    The raw KPI store is noisy (several candidates per year: FR/EN, annual/interim,
    plus occasional bad extractions). Two safeguards make this trustworthy:
      1. Prefer annual reports, then keep the candidate closest to the median.
      2. Plausibility filter: a value that is implausible for the metric family
         (e.g. a revenue of 73) is dropped. Returning nothing for a year is far
         safer than returning a wrong figure — the agent then falls back to the
         retriever_tool, which reads and cites the actual passage.
    """
    qs = FinancialMetric.objects.filter(
        metric_name=metric_name,
        reliable=True,
        extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
    ).select_related("document")
    if years:
        qs = qs.filter(year__in=years)

    by_year = {}
    for m in qs:
        by_year.setdefault(m.year, []).append(m)

    results = []
    for year in sorted(by_year):
        candidates = [m for m in by_year[year] if _is_plausible(metric_name, float(m.value))]
        if not candidates:
            continue  # no trustworthy value this year -> omit rather than guess
        # Prefer annual reports when available; they are the most complete source.
        annual = [m for m in candidates if m.document.document_type == "annual_report"]
        pool = annual or candidates
        # Pick the candidate closest to the median value -> robust to outliers.
        median_value = statistics.median(float(m.value) for m in pool)
        chosen = min(pool, key=lambda m: abs(float(m.value) - median_value))
        results.append({
            "year": year,
            "value": float(chosen.value),
            "unit": "MAD",  # HPS reports are denominated in Moroccan dirhams
            "source": _source_label(chosen.document.document_type, chosen.year),
            "document_id": chosen.document_id,
            "page": chosen.page_reference,
        })
    return results


# Absolute financial-statement totals for HPS are in the tens of millions of MAD
# at least; ratios are percentages. Anything outside these ranges is a bad
# extraction (a per-share figure, a fragment, a mis-read cell).
_ABSOLUTE_METRICS = {"revenue", "net_income", "ebitda", "ebit", "assets", "liabilities", "equity",
                     "cash_flow", "cash", "current_assets", "current_liabilities",
                     "retained_earnings", "working_capital", "net_debt"}
_RATIO_METRICS = {"roe", "roa", "operating_margin", "net_margin", "ebitda_margin"}
_ABSOLUTE_MIN = 10_000_000  # 10 M MAD floor
_ABSOLUTE_MAX = 100_000_000_000  # 100 B MAD ceiling (sanity)


def _is_plausible(metric_name, value):
    if metric_name in _ABSOLUTE_METRICS:
        return _ABSOLUTE_MIN <= abs(value) <= _ABSOLUTE_MAX
    if metric_name in _RATIO_METRICS:
        return 0 < value <= 1000  # percentage-like, lenient on stored scale
    return True


# Map a free-text metric description to a canonical FinancialMetric key, so the
# fast DB path can be tried before the slow live LLM extraction. Longer / more
# specific phrases first (e.g. "résultat d'exploitation" before generic terms) —
# _canonical_metric returns on the FIRST match, so a ratio's keywords ("marge
# d'ebitda", "rentabilité des capitaux propres") MUST be listed before the
# absolute-metric keywords they contain as substrings ("ebitda", "capitaux
# propres"), or they'd silently resolve to the wrong (absolute, not %) metric —
# a real bug found by testing: "ROE" questions returned raw equity in DH
# instead of the already-computed ROE percentage, because "capitaux propres"
# matched first.
_METRIC_KEYWORDS = [
    # --- ratios: must precede the absolute metrics they're built from ---
    ("rentabilité des capitaux propres", "roe"), ("rentabilité financière", "roe"),
    ("return on equity", "roe"), ("roe", "roe"),
    ("rentabilité des actifs", "roa"), ("rentabilité économique", "roa"),
    ("return on assets", "roa"), ("roa", "roa"),
    ("marge d'ebitda", "ebitda_margin"), ("marge ebitda", "ebitda_margin"),
    ("marge nette", "net_margin"), ("marge bénéficiaire nette", "net_margin"),
    ("marge d'exploitation", "operating_margin"), ("marge opérationnelle", "operating_margin"),
    ("operating margin", "operating_margin"), ("operating profitability", "operating_margin"),
    # --- new balance-sheet sub-metrics: must precede the broader metrics whose
    # keywords they're a substring of ("actif circulant" contains "actif",
    # "passif circulant" contains "passif") — same substring-shadowing rule as
    # above. Real bug found live: these queries were caught by the generic
    # assets/liabilities keywords below and answered from the wrong metric. ---
    ("actif circulant", "current_assets"),
    ("passif circulant", "current_liabilities"),
    ("fonds de roulement", "working_capital"),
    ("réserves consolidées", "retained_earnings"), ("report à nouveau", "retained_earnings"),
    ("dette nette", "net_debt"), ("dette financière nette", "net_debt"),
    # "trésorerie" alone is a BALANCE (cash on hand) in everyday French finance
    # usage — only "flux de trésorerie" is the FLOW. These flow-specific phrases
    # must come first, or "trésorerie" would swallow them via substring match.
    ("flux de trésorerie", "cash_flow"), ("cash-flow", "cash_flow"), ("cash flow", "cash_flow"),
    ("trésorerie disponible", "cash"), ("disponibilités", "cash"), ("trésorerie", "cash"),
    # --- absolute metrics ---
    ("chiffre d'affaires", "revenue"), ("chiffres d'affaires", "revenue"),
    ("affaires", "revenue"), ("revenus", "revenue"), ("ventes", "revenue"),
    ("résultat net", "net_income"), ("resultat net", "net_income"), ("bénéfice net", "net_income"),
    ("ebitda", "ebitda"),
    ("résultat d'exploitation", "ebit"), ("résultat opérationnel", "ebit"), ("ebit", "ebit"),
    ("capitaux propres", "equity"), ("fonds propres", "equity"),
    ("total des actifs", "assets"), ("total actif", "assets"), ("actifs", "assets"), ("actif", "assets"),
    ("total des dettes", "liabilities"), ("dettes", "liabilities"), ("passif", "liabilities"),
    # English aliases keep the same canonical store usable by the multilingual
    # chart/parser path instead of falling back to a free-form LLM answer.
    ("net income", "net_income"), ("turnover", "revenue"), ("revenue", "revenue"),
    ("sales", "revenue"),
    ("net profit", "net_income"),
    ("cash flow", "cash_flow"), ("cashflow", "cash_flow"),
    ("net debt", "net_debt"), ("working capital", "working_capital"),
    ("current assets", "current_assets"), ("current liabilities", "current_liabilities"),
    ("assets", "assets"), ("liabilities", "liabilities"), ("equity", "equity"),
    ("operating income", "ebit"), ("operating profit", "ebit"),
]


def _canonical_metric(description):
    # Normalise the various apostrophe glyphs so "d'affaires" matches "d'affaires".
    d = (description or "").lower().replace("’", "'").replace("`", "'")
    folded = "".join(
        character
        for character in unicodedata.normalize("NFKD", d)
        if not unicodedata.combining(character)
    )
    compact = re.sub(r"[^a-z0-9]", "", folded)
    # Accept the canonical identifiers exposed by diagnostics and API clients
    # (for example ``operating_margin``), not only their natural-language labels.
    identifier = re.sub(r"[^a-z0-9]+", "_", folded).strip("_")
    canonical_names = {key for _, key in _METRIC_KEYWORDS}
    if identifier in canonical_names:
        return identifier
    # Users frequently omit the final "s" or make a small typo in "affaires".
    # They also concatenate the expression ("chiffredaffaires"). Keep this
    # tolerance on the concept itself instead of hard-coding complete prompts.
    if (
        re.search(r"\bchiffres?\s+d\s*'?\s*affair\w*", d)
        or re.search(r"chiffres?d?affair\w*", compact)
    ):
        return "revenue"
    for keyword, key in _METRIC_KEYWORDS:
        if keyword in d:
            return key
    return None


def kpi_lookup(metric_canonical, years):
    """Fast path: read the pre-extracted, cleaned figures straight from the DB.

    A few-millisecond SQL read instead of a ~30-60s live LLM extraction per year.
    Only rows validated by the cleaning pass (reliable=True) are returned, with the
    stored citation (page + source_text), so answers stay auditable. Returns the same
    shape as financial_series_tool: [{year, value, source, page, quote}].
    """
    # LLM: cited passages extracted from the reports. COMPUTED: ratios derived
    # in code from already-validated figures (ROE, ROA, margins, EBITDA — see
    # compute_ratios.py). Excluding COMPUTED here was a real bug: it silently
    # sent every ROE/ROA/margin question down the slow live-extraction path,
    # which then predictably failed since reports rarely state these as a
    # directly quotable line — the fast path existed but was never reachable.
    qs = (FinancialMetric.objects
          .filter(metric_name=metric_canonical, year__in=list(years),
                  extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
                  reliable=True)
          .select_related("document"))
    by_year = {}
    for m in qs:
        by_year.setdefault(m.year, []).append(m)
    results = []
    for year in sorted(by_year):
        candidates = by_year[year]
        # Prefer annual reports; among candidates keep the one closest to the median.
        pool = [m for m in candidates if m.document.document_type == "annual_report"] or candidates
        median_value = statistics.median(float(m.value) for m in pool)
        chosen = min(pool, key=lambda m: abs(float(m.value) - median_value))
        results.append({
            "year": year,
            "value": float(chosen.value),
            "unit": chosen.unit or ("percent" if metric_canonical in _RATIO_METRICS else "MAD"),
            "currency": None if metric_canonical in _RATIO_METRICS else "MAD",
            "scope": chosen.scope,
            "source": _source_label(chosen.document.document_type, chosen.year),
            "document_id": chosen.document_id,
            "document_type": chosen.document.document_type,
            "publication_year": chosen.document.year,
            "page": chosen.page_reference,
            "section": chosen.section or None,
            "quote": chosen.source_text or "",
            "extraction_method": chosen.extraction_method,
            # Real signal, not a fabricated score: this row only exists here
            # because it passed extract_kpi's plausibility check AND
            # clean_kpis' Total-Passif/temporal-outlier checks.
            "verified": True,
        })
    return results


def _deterministic_table_lookup(metric_canonical, years):
    """Recover missing KPI values directly from indexed financial tables.

    The cleaned ``FinancialMetric`` table remains the preferred fast path. When
    a row is absent there, inspect the annual report for the exercise and its
    following vintage: annual reports commonly repeat the prior exercise in a
    comparative column. This parser is deterministic and preserves the exact
    table row, page and document; the narrow LLM extractor remains a last resort.
    """
    # Lazy import avoids coupling the basic tools module to the report-vintage
    # workflow at import time. report_comparison does not import this module.
    from documents.services.agent.report_comparison import (
        _annual_document,
        _table_chunks,
        extract_comparative_values,
    )

    results = []
    chunks_by_document = {}
    for year in sorted(set(years)):
        for report_year in (year, year + 1):
            document = _annual_document(report_year)
            if document is None:
                continue
            if document.id not in chunks_by_document:
                chunks_by_document[document.id] = _table_chunks(document.id)
            extracted = extract_comparative_values(
                chunks_by_document[document.id],
                year,
                {metric_canonical},
            ).get(metric_canonical)
            if extracted is None:
                continue
            is_ratio = metric_canonical in _RATIO_METRICS
            results.append({
                "year": year,
                "value": extracted.value,
                "unit": "percent" if is_ratio else "MAD",
                "currency": None if is_ratio else "MAD",
                "scope": "unknown",
                "source": _source_label(document.document_type, document.year),
                "document_id": document.id,
                "document_type": document.document_type,
                "publication_year": document.year,
                "page": extracted.page,
                "section": None,
                "quote": extracted.quote,
                "extraction_method": extracted.source_mode,
                "verified": True,
                "source_mode": extracted.source_mode,
                "basis": extracted.basis,
            })
            break
    return results


# --------------------------------------------------------------------------- #
# 2b. financial_series_tool — reliable multi-year figures via decomposition
# --------------------------------------------------------------------------- #
def financial_series_tool(metric_description, years):
    """Retrieve ONE consistent figure per year for a described financial metric.

    This is the reliable path for multi-year comparisons. It applies two fixes to
    the weakness of a single agent handling everything at once:
      1. Decompose: loop over years one at a time (the model can never mix years).
      2. Fix the concept: for each year, a focused retrieval + a narrow LLM
         extraction of exactly `metric_description`, so all years are comparable.

    metric_description: natural language, e.g. "chiffre d'affaires consolidé du groupe".
    years: list of years, e.g. [2020, 2024].
    Returns [{year, value, source, page, quote}] (years with no reliable value omitted).
    """
    # Fast path: serve whatever the cleaned KPI table already holds (instant, no LLM).
    series = FinancialSeriesResult()
    candidate_sources = []
    remaining = list(years)
    metric_key = _canonical_metric(metric_description)
    if metric_key:
        db_hits = kpi_lookup(metric_key, years)
        series.extend(db_hits)
        found = {h["year"] for h in db_hits}
        remaining = [y for y in years if y not in found]

        # The normalized KPI table is intentionally conservative and can miss
        # a valid row that is nevertheless present in an indexed statement.
        # Reuse the report-comparison table parser before asking an LLM to infer
        # a value from free-form retrieval chunks.
        if remaining:
            table_hits = _deterministic_table_lookup(metric_key, remaining)
            series.extend(table_hits)
            found.update(hit["year"] for hit in table_hits)
            remaining = [year for year in remaining if year not in found]

    # Retrieval fallback, only for years still missing from the validated table.
    # Include the following report vintage: annual reports commonly repeat the
    # prior exercise in a comparative column (report 2025 -> exercise 2024).
    for year in remaining:
        # Target the financial-statement sections (income statement / balance sheet /
        # cash flow / key figures): the benchmark showed plain search surfaces
        # narrative prose instead of the statement holding the figure, which starved
        # the extractor and returned an empty series. Fall back to an untargeted
        # search if a report has no section-typed chunks for that year.
        report_years = [year, year + 1]
        chunks = _retriever.search(query=f"{metric_description} exercice {year}", top_k=10,
                                   years=report_years, section_types=_FINANCIAL_SECTIONS)
        if not chunks:
            chunks = _retriever.search(
                query=f"{metric_description} exercice {year}",
                top_k=10,
                years=report_years,
            )
        if not chunks:
            continue
        # Preserve the strongest references if the narrow extractor cannot
        # validate a figure. Downstream code may display these candidates, but
        # must never use them as confirmed financial facts.
        year_candidates = [
            {
                "year": year,
                "source": _source_label(chunk["document_type"], chunk["year"]),
                "document_id": chunk["document_id"],
                "document_type": chunk["document_type"],
                "publication_year": chunk["year"],
                "page": chunk["page_number"],
                "section": chunk.get("section") or None,
                "text": (chunk.get("content_text") or "")[:1500],
                "rank": rank,
                "verified": False,
                "evidence_status": "candidate",
                "candidate_for": metric_key or metric_description,
                "candidate_year": year,
                "candidate_reason": "retrieved_but_figure_not_validated",
            }
            for rank, chunk in enumerate(chunks[:3], start=1)
        ]
        # Cap each passage: a full financial table can be thousands of chars, and 10
        # of them overflow the extractor's context window, truncating it into garbage.
        context = "\n---\n".join(
            f"[SOURCE {index} | {_source_label(c['document_type'], c['year'])}, "
            f"p.{c['page_number']}] {c['content_text'][:1200]}"
            for index, c in enumerate(chunks, start=1)
        )
        extracted = _extract_figure(metric_description, year, context)
        if extracted is None:
            candidate_sources.extend(year_candidates)
            continue
        source_index = extracted.get("source_index", 1) - 1
        if not 0 <= source_index < len(chunks):
            candidate_sources.extend(year_candidates)
            continue
        source_chunk = chunks[source_index]
        quote = extracted.get("quote", "")
        normalized_quote = " ".join(quote.lower().split())
        normalized_chunk = " ".join((source_chunk.get("content_text") or "").lower().split())
        if not normalized_quote or normalized_quote not in normalized_chunk:
            candidate_sources.extend(year_candidates)
            continue
        series.append({
            "year": year,
            "value": extracted["value"],
            "unit": "percent" if metric_key in _RATIO_METRICS else "MAD",
            "currency": None if metric_key in _RATIO_METRICS else "MAD",
            "scope": source_chunk.get("scope") or "unknown",
            "source": _source_label(source_chunk["document_type"], source_chunk["year"]),
            "document_id": source_chunk["document_id"],
            "document_type": source_chunk["document_type"],
            "publication_year": source_chunk["year"],
            "page": source_chunk["page_number"],
            "section": source_chunk.get("section") or None,
            "quote": quote,
            # _extract_figure() already rejected any candidate whose reported
            # value doesn't literally appear in its own quote — real check, not cosmetic.
            "verified": True,
            "source_mode": "hybrid_retrieval",
        })
    # DB hits + fallback hits may be interleaved; keep the series chronological so
    # compare_metric_tool reads series[0] as earliest and series[-1] as latest.
    series.sort(key=lambda d: d["year"])
    series.candidate_sources = candidate_sources
    return series


def compare_metric_tool(metric_description, years):
    """Turn-key multi-year comparison: retrieve one reliable figure per year, then
    compute total growth and annualised CAGR IN CODE.

    This is the locked path for any evolution / growth / CAGR / cross-year comparison.
    It exists because the 9B agent, left to chain the pieces itself, drifted run-to-run
    (picked a different revenue line, or annualised with the wrong period count). Here
    the agent makes ONE call and never picks figures or does arithmetic.

    Returns {series, first, last, growth_pct, cagr_pct, periods_years}; the computed
    fields are omitted when fewer than two years yield a reliable figure.
    """
    series = financial_series_tool(metric_description, sorted(set(years)))
    result = {"series": series}
    if len(series) < 2:
        return result
    first, last = series[0], series[-1]
    v0, v1, y0, y1 = first["value"], last["value"], first["year"], last["year"]
    result["first"] = {"year": y0, "value": v0, "source": first["source"],
                       "document_id": first.get("document_id"), "page": first["page"]}
    result["last"] = {"year": y1, "value": v1, "source": last["source"],
                      "document_id": last.get("document_id"), "page": last["page"]}
    result["periods_years"] = y1 - y0
    # Absolute variation, computed here so the agent states it verbatim instead of
    # re-deriving it in prose (it once wrote "-28 millions" for a -333M change).
    result["absolute_change"] = round(v1 - v0, 2)
    growth = calculator_tool("growth", [v0, v1])
    if "result" in growth:
        result["growth_pct"] = growth["result"]
    # Annualise with the REAL span between the two found years, not the value count.
    cagr = calculator_tool("cagr", [v0, v1], periods=y1 - y0)
    if "result" in cagr:
        result["cagr_pct"] = cagr["result"]
    # Flag apples-to-oranges: a figure sourced from an interim/quarterly report is
    # likely a partial year, so comparing it to a full year must be caveated.
    notes = []
    for entry in (first, last):
        if any(w in entry.get("source", "") for w in ("Semestriel", "Trimestriel", "Communiqué")):
            notes.append(
                f"Les données {entry['year']} proviennent d'un rapport intermédiaire "
                f"(exercice possiblement partiel) : comparaison à interpréter avec prudence."
            )
    if notes:
        result["notes"] = notes
    return result


def _extract_figure(metric_description, year, context):
    """Ask the LLM for a single figure from focused context; return None if unsure."""
    metric_key = _canonical_metric(metric_description)
    is_ratio = metric_key in _RATIO_METRICS
    expected_unit = "pourcentage (%)" if is_ratio else "MAD"
    prompt = render_prompt(
        "figure_extraction",
        YEAR=year,
        CONTEXT=context,
        METRIC_DESCRIPTION=metric_description,
        EXPECTED_UNIT=expected_unit,
        VALUE_INSTRUCTION=(
            "La valeur est exprimée en points de pourcentage, par exemple 9.7 pour 9,7 %."
            if is_ratio
            else "La valeur est en MAD, en chiffres entiers sans espaces."
        ),
    )
    try:
        resp = requests.post(OLLAMA_CHAT_URL, json={
            "model": EXTRACTION_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json", "think": False, "stream": False, "keep_alive": "30m",
            # num_ctx must be large enough to hold the (capped) financial-table
            # context; the Ollama default (~2k) silently truncates it and the model
            # then emits an empty '{' instead of the figure.
            "options": {"temperature": 0, "num_predict": 512, "num_ctx": 8192},
        }, timeout=120)
        resp.raise_for_status()
        # Despite format=json, the model sometimes wraps its JSON in ```json fences;
        # strip them before parsing (otherwise json.loads throws and a correct figure
        # is silently dropped). Mirrors the same guard in retrieval._paraphrase.
        content = re.sub(r"^```(?:json)?|```$", "", resp.json()["message"]["content"].strip(),
                         flags=re.MULTILINE).strip()
        data = json.loads(content)
    except (requests.RequestException, json.JSONDecodeError, KeyError):
        return None

    value = data.get("value")
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if is_ratio:
        if not (-1000 <= value <= 1000):
            return None
    elif not (_ABSOLUTE_MIN <= abs(value) <= _ABSOLUTE_MAX):
        return None
    # Deterministic self-consistency check: the reported value must actually
    # appear in the quote (accepts both the raw figure and the "246.6 MMAD"
    # key-figures-table spelling — see kpi_extraction.py::quote_confirms_value
    # for the real EBITDA case that motivated the second form). Rejects cases
    # where the model invents a number inconsistent with its own citation.
    quote = data.get("quote", "")
    if is_ratio:
        number_tokens = re.findall(r"-?\d+(?:[.,]\d+)?", quote.replace(" ", ""))
        if not any(abs(float(token.replace(",", ".")) - value) <= 0.01 for token in number_tokens):
            return None
    elif not quote_confirms_value(value, quote):
        return None
    try:
        source_index = int(data.get("source_index"))
    except (TypeError, ValueError):
        return None
    return {"value": value, "quote": quote, "source_index": source_index}


# --------------------------------------------------------------------------- #
# 3. calculator_tool — deterministic arithmetic on figures (not done by the LLM)
# --------------------------------------------------------------------------- #
def calculator_tool(operation, values, periods=None):
    """Perform a numeric computation on a list of values.

    operation: 'growth'  -> percentage change from values[0] to values[-1]
               'cagr'     -> compound annual growth rate over the period
               'ratio'    -> values[0] / values[1]
               'sum'/'avg'-> aggregate
    periods: number of YEARS elapsed, required for a correct 'cagr' when only the
             first and last value are passed (e.g. 2019->2024 is 5 periods, not 1).
             If omitted, falls back to len(values)-1 (correct only when every yearly
             value is supplied).
    Returns {operation, result} or {error} on invalid input.
    """
    nums = [float(v) for v in values]
    if operation == "growth":
        if len(nums) < 2 or nums[0] == 0:
            return {"error": "growth needs two values and a non-zero start"}
        return {"operation": "growth", "result": round((nums[-1] - nums[0]) / nums[0] * 100, 2), "unit": "%"}
    if operation == "cagr":
        if len(nums) < 2 or nums[0] <= 0:
            return {"error": "cagr needs a positive start value"}
        # Annualising needs the real number of years, which two endpoint values
        # cannot convey (len-1 would be 1, collapsing CAGR into total growth).
        n = int(periods) if periods else len(nums) - 1
        if n < 1:
            return {"error": "cagr needs periods >= 1"}
        return {"operation": "cagr", "result": round(((nums[-1] / nums[0]) ** (1 / n) - 1) * 100, 2), "unit": "%"}
    if operation == "ratio":
        if len(nums) < 2 or nums[1] == 0:
            return {"error": "ratio needs two values and a non-zero denominator"}
        return {"operation": "ratio", "result": round(nums[0] / nums[1], 4)}
    if operation == "sum":
        return {"operation": "sum", "result": sum(nums)}
    if operation == "avg":
        return {"operation": "avg", "result": round(sum(nums) / len(nums), 4)}
    return {"error": f"unknown operation '{operation}'"}


# --------------------------------------------------------------------------- #
# 4. chart_tool — render a chart to a PNG file, return its path
# --------------------------------------------------------------------------- #
_DEFAULT_CHART_COLOR = "#c8102e"  # HPS red

# Named colors the user can ask for in plain French, mapped to real hex values —
# so "je veux un graphique bleu" resolves to something deliberate, not whatever
# matplotlib's default "blue" happens to be.
_NAMED_COLORS = {
    "rouge": "#c8102e", "bleu": "#1f4c73", "vert": "#2b7a4b", "orange": "#d9822b",
    "violet": "#6b4ba1", "gris": "#5a6270", "noir": "#14171b", "jaune": "#d4a017",
    "turquoise": "#1f9d8a",
}
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

# A qualitative palette for multi-slice charts (pie) when only one color is
# given — a pie in a single flat color would just be an unreadable blob.
_PALETTE = ["#c8102e", "#1f4c73", "#2b7a4b", "#d9822b", "#6b4ba1", "#d4a017", "#1f9d8a", "#5a6270"]


def _resolve_color(color):
    """Accepts a hex string ('#1f4c73'), a French color name ('bleu'), or None."""
    if not color:
        return _DEFAULT_CHART_COLOR
    color = color.strip().lower()
    if _HEX_RE.match(color):
        return color
    return _NAMED_COLORS.get(color, _DEFAULT_CHART_COLOR)


def _ink_for(hex_color):
    """White or near-black text, whichever clears contrast against hex_color.

    A label drawn INSIDE a colored fill is the one case where text can't just
    use a fixed ink token — picking one color for every slice left percentages
    unreadable on the darker slots (navy, purple) while a fixed white would in
    turn fail on the lighter ones (yellow, orange). Relative luminance (WCAG
    formula) decides per-slice instead of guessing one answer for all of them.
    """
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    channel = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    luminance = 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
    return "#14171b" if luminance > 0.42 else "#ffffff"


def _rotated_palette(lead_color, n):
    """n colors from the shared palette, starting at lead_color if it's in it.

    Used for bar/pie: each bar or slice is a distinct category, so one flat
    color would make them indistinguishable — but the user's color choice
    should still be respected as WHERE the palette starts, not discarded.
    """
    start = _PALETTE.index(lead_color) if lead_color in _PALETTE else 0
    rotated = _PALETTE[start:] + _PALETTE[:start]
    return [rotated[i % len(rotated)] for i in range(n)]


def chart_tool(chart_type, labels, values, title="", ylabel="", color=None, colors=None):
    """Generate a chart image from labels + values and save it to disk.

    chart_type: 'bar', 'bar_horizontal', 'line', 'pie', or 'area'. labels:
    x-axis (e.g. years) or pie slice names — for 'bar_horizontal', long
    category names (e.g. document titles) read better than on a vertical axis.
    values: y-axis or pie slice sizes. color: hex ('#1f4c73') or a French
    color name ('bleu', 'vert', 'orange'...) — defaults to HPS red if omitted
    or unrecognized. For bars and pie, `colors` may provide one color per value;
    when absent, bars stay flat and pie uses a readable rotated palette.
    Returns {path} to the saved PNG, or {error}.
    """
    if len(labels) != len(values):
        return {"error": "labels and values must have the same length"}
    if chart_type not in ("bar", "bar_horizontal", "line", "pie", "area"):
        return {"error": f"chart_type inconnu : '{chart_type}' (attendu : bar, bar_horizontal, line, pie, area)"}

    resolved_color = _resolve_color(color)
    requested_colors = [_resolve_color(c) for c in (colors or [])]
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.8), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    labels = [str(l) for l in labels]
    values = [float(v) for v in values]

    _INK = "#14171b"
    _GRID = "#d9dde3"

    def _number_formatter(max_value):
        if max_value >= 1_000_000_000:
            return FuncFormatter(lambda x, _pos: f"{x / 1_000_000_000:.1f} Md")
        if max_value >= 1_000_000:
            return FuncFormatter(lambda x, _pos: f"{x / 1_000_000:.0f} M")
        if max_value >= 1_000:
            return FuncFormatter(lambda x, _pos: f"{x / 1_000:.0f} k")
        return FuncFormatter(lambda x, _pos: f"{x:.0f}")

    if chart_type == "line":
        # A single continuous stroke: one color per data POINT wouldn't read as
        # a trend line, it'd look broken — this is the one type where a flat
        # color is the right choice, not a compromise.
        ax.plot(labels, values, marker="o", color=resolved_color, linewidth=2.6, markersize=6)
        ax.grid(axis="y", color=_GRID, alpha=0.65)
    elif chart_type == "area":
        ax.fill_between(labels, values, color=resolved_color, alpha=0.4)
        ax.plot(labels, values, color=resolved_color, linewidth=2.4)
        ax.grid(axis="y", color=_GRID, alpha=0.65)
    elif chart_type in ("pie", "bar", "bar_horizontal"):
        if chart_type == "pie":
            colors = requested_colors or _rotated_palette(resolved_color, len(values))
            if len(colors) < len(values):
                colors = colors + _rotated_palette(resolved_color, len(values) - len(colors))
            colors = colors[:len(values)]
            _, texts, autotexts = ax.pie(
                values, labels=labels, colors=colors, autopct="%1.1f%%",
                textprops={"fontweight": "bold", "color": _INK},
            )
            # The category label sits OUTSIDE its slice (on the plain white
            # background), so it always uses plain ink; the percentage sits
            # INSIDE the colored wedge, so its color must follow that wedge's
            # own luminance instead — a fixed choice fails on half the palette.
            for autotext, wedge_color in zip(autotexts, colors):
                autotext.set_color(_ink_for(wedge_color))
                autotext.set_fontweight("bold")
            ax.axis("equal")
        elif chart_type == "bar_horizontal":
            # Top-to-bottom in reading order (first label at the top), not
            # matplotlib's default bottom-up bar order.
            bar_colors = requested_colors or [resolved_color] * len(values)
            if len(bar_colors) < len(values):
                bar_colors = bar_colors + [resolved_color] * (len(values) - len(bar_colors))
            ax.barh(labels[::-1], values[::-1], color=bar_colors[::-1], alpha=0.96)
            ax.grid(axis="x", color=_GRID, alpha=0.65)
        else:
            bar_colors = requested_colors or [resolved_color] * len(values)
            if len(bar_colors) < len(values):
                bar_colors = bar_colors + [resolved_color] * (len(values) - len(bar_colors))
            ax.bar(labels, values, color=bar_colors[:len(values)], alpha=0.96)
            ax.grid(axis="y", color=_GRID, alpha=0.65)

    ax.set_title(title, fontsize=14, fontweight="bold", color=_INK, pad=14)
    ax.tick_params(labelsize=10.5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_color(_INK)
    if chart_type in ("bar", "line", "area") and len(labels) > 10:
        fig.set_size_inches(min(14, 8.6 + 0.22 * (len(labels) - 10)), 4.8)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    if chart_type == "bar_horizontal":
        ax.xaxis.set_major_formatter(_number_formatter(max(abs(v) for v in values) if values else 0))
    elif chart_type in ("bar", "line", "area"):
        ax.yaxis.set_major_formatter(_number_formatter(max(abs(v) for v in values) if values else 0))
    for spine in ax.spines.values():
        spine.set_color("#8b8f99")
        spine.set_linewidth(1.0)
    if chart_type == "bar_horizontal":
        ax.set_xlabel(ylabel, fontweight="bold", color=_INK)  # the value axis is horizontal here
    elif chart_type != "pie":
        ax.set_ylabel(ylabel, fontweight="bold", color=_INK)
    fig.tight_layout()

    filename = f"chart_{uuid.uuid4().hex[:8]}.png"
    path = CHARTS_DIR / filename
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    # A raw filesystem path (the old return value) means nothing to a browser —
    # the agent embeds this string verbatim as a markdown image link, so it
    # must already be a URL the frontend can actually fetch (see
    # views.py::chart_image, served through the Vite proxy in dev).
    return {"path": f"/api/chart-image/{filename}"}


def comparative_chart_tool(chart_type, series, title="", colors=None):
    """Render several comparable KPI series on one shared time axis."""
    if chart_type not in {"line", "bar"}:
        return {"error": "un graphique multi-KPI accepte line ou bar"}
    if not series or len(series) < 2:
        return {"error": "au moins deux séries sont requises"}
    labels = series[0].get("labels") or []
    if not labels or any((item.get("labels") or []) != labels for item in series):
        return {"error": "les séries doivent couvrir les mêmes périodes"}
    if any(len(item.get("values") or []) != len(labels) for item in series):
        return {"error": "chaque série doit contenir une valeur par période"}

    requested = [_resolve_color(color) for color in (colors or [])]
    palette = requested or _PALETTE
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.2), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    x = list(range(len(labels)))
    if chart_type == "line":
        for index, item in enumerate(series):
            ax.plot(
                x,
                [float(value) for value in item["values"]],
                marker="o",
                linewidth=2.4,
                markersize=5.5,
                color=palette[index % len(palette)],
                label=item.get("label") or item.get("metric"),
            )
    else:
        width = 0.72 / len(series)
        start = -0.36 + width / 2
        for index, item in enumerate(series):
            positions = [value + start + index * width for value in x]
            ax.bar(
                positions,
                [float(value) for value in item["values"]],
                width=width,
                color=palette[index % len(palette)],
                label=item.get("label") or item.get("metric"),
            )
    ax.set_xticks(x, labels)
    ax.set_title(title or "Comparaison des indicateurs", fontsize=14, fontweight="bold")
    ax.grid(axis="y", color="#d9dde3", alpha=0.65)
    ax.legend(frameon=False)
    ax.tick_params(labelsize=10.5)
    for spine in ax.spines.values():
        spine.set_color("#8b8f99")
    max_value = max(
        (abs(float(value)) for item in series for value in item["values"]),
        default=0,
    )
    if max_value >= 1_000_000_000:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value / 1_000_000_000:.1f} Md"))
    elif max_value >= 1_000_000:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value / 1_000_000:.0f} M"))
    fig.tight_layout()
    filename = f"chart_{uuid.uuid4().hex[:8]}.png"
    fig.savefig(CHARTS_DIR / filename, dpi=130, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    return {"path": f"/api/chart-image/{filename}"}


# --------------------------------------------------------------------------- #
# 5. market_data_tool — live market snapshot (price, market cap, P/E, beta...)
# --------------------------------------------------------------------------- #
_MARKET_DATA_MAX_AGE = timezone.timedelta(hours=6)


def _latest_net_income():
    """Most recent reliable net_income row, for the market_cap-based P/E cross-check."""
    row = (FinancialMetric.objects
           .filter(metric_name="net_income", reliable=True,
                    extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED])
           .order_by("-year")
           .first())
    if row is None:
        return None
    return {"year": row.year, "value": float(row.value)}


def _get_market_snapshot(force_refresh=False):
    """Latest MarketData row, re-scraping if missing/stale. Returns (snapshot, error)."""
    snapshot = MarketData.objects.first()  # Meta.ordering = -scraped_at
    stale = snapshot is None or (timezone.now() - snapshot.scraped_at) > _MARKET_DATA_MAX_AGE
    if force_refresh or stale:
        try:
            fresh = fetch_market_snapshot()
            snapshot = MarketData.objects.create(**fresh)
        except Exception as exc:
            if snapshot is None:
                return None, f"Scraping échoué et aucun relevé en cache : {exc}"
            # Fall through on a cached-but-stale snapshot rather than fail outright.
    return snapshot, None


def market_data_tool(force_refresh: bool = False) -> dict:
    """Cours de bourse, capitalisation, P/E, beta et rendement du dividende HPS.

    Scrape stockanalysis.com (voir services/market_data.py pour le choix de la
    source) si aucun relevé n'existe ou si le dernier date de plus de 6h ;
    sinon réutilise le dernier relevé en cache pour rester rapide.

    Calcule aussi un P/E "maison" (capitalisation / notre résultat net déjà
    vérifié dans les rapports HPS), à comparer au P/E affiché par la source
    boursière — les deux peuvent légèrement diverger si leur résultat net
    TTM ne couvre pas exactement le même exercice que le nôtre.

    N'INCLUT PAS l'EV/EBITDA ni l'Altman Z-score — utilise `valuation_tool`
    pour ceux-là.
    """
    snapshot, error = _get_market_snapshot(force_refresh)
    if error:
        return {"error": error}

    result = {
        "price": float(snapshot.price),
        "currency": snapshot.currency,
        "market_cap": float(snapshot.market_cap) if snapshot.market_cap is not None else None,
        "shares_outstanding": float(snapshot.shares_outstanding) if snapshot.shares_outstanding is not None else None,
        "pe_ratio_source": float(snapshot.pe_ratio) if snapshot.pe_ratio is not None else None,
        "eps": float(snapshot.eps) if snapshot.eps is not None else None,
        "beta": float(snapshot.beta) if snapshot.beta is not None else None,
        "dividend_yield_pct": float(snapshot.dividend_yield_pct) if snapshot.dividend_yield_pct is not None else None,
        "week52_low": float(snapshot.week52_low) if snapshot.week52_low is not None else None,
        "week52_high": float(snapshot.week52_high) if snapshot.week52_high is not None else None,
        "source": "stockanalysis.com",
        "source_url": snapshot.source_url,
        "scraped_at": snapshot.scraped_at.isoformat(),
    }

    net_income = _latest_net_income()
    if net_income and result["market_cap"]:
        result["pe_ratio_computed"] = round(result["market_cap"] / net_income["value"], 2)
        result["pe_ratio_computed_basis"] = f"market_cap / résultat net {net_income['year']} (rapports HPS)"

    if result.get("beta") is not None and abs(result["beta"]) < 0.1:
        result["note"] = (
            "Beta proche de zéro, cohérent avec un très faible volume d'échange "
            "sur ce titre (illiquidité) — peu fiable comme entrée d'un calcul de WACC/CAPM."
        )
    return result


# --------------------------------------------------------------------------- #
# 6. valuation_tool — EV/EBITDA and Altman Z-score (market data + balance sheet)
# --------------------------------------------------------------------------- #
_Z_SCORE_METRICS = ["current_assets", "current_liabilities", "retained_earnings",
                    "ebit", "assets", "equity", "revenue"]


def _reliable_for_year(metric_name, year):
    return (FinancialMetric.objects
            .filter(metric_name=metric_name, year=year, reliable=True,
                    extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED])
            .first())


def valuation_tool() -> dict:
    """EV/EBITDA et score Altman Z pour HPS — combine le bilan (rapports) avec
    la capitalisation boursière ACTUELLE (marché).

    EV/EBITDA : EV = capitalisation boursière + dette financière nette
    (dernière année où `net_debt` ET `ebitda` sont tous deux disponibles).

    Score Altman Z (formule entreprise cotée) : cherche la PLUS RÉCENTE année
    où les 7 lignes de bilan/résultat nécessaires (actif circulant, passif
    circulant, réserves, EBIT, total actifs, capitaux propres, chiffre
    d'affaires) sont TOUTES fiables simultanément. Si aucune année n'est
    complète, renvoie explicitement ce qui manque plutôt que d'approximer
    avec une donnée partielle ou un proxy — un Z-score construit sur un
    mélange d'années ne mesurerait rien de réel.
    """
    snapshot, error = _get_market_snapshot()
    if error:
        return {"error": error}
    market_cap = float(snapshot.market_cap) if snapshot.market_cap is not None else None
    result = {"market_cap": market_cap, "market_cap_scraped_at": snapshot.scraped_at.isoformat()}

    # --- EV / EBITDA -------------------------------------------------- #
    ev_years = sorted(set(
        FinancialMetric.objects.filter(metric_name="net_debt", reliable=True).values_list("year", flat=True)
    ) & set(
        FinancialMetric.objects.filter(metric_name="ebitda", reliable=True).values_list("year", flat=True)
    ), reverse=True)
    if ev_years and market_cap:
        year = ev_years[0]
        net_debt = _reliable_for_year("net_debt", year)
        ebitda = _reliable_for_year("ebitda", year)
        ev = market_cap + float(net_debt.value)
        result["ev"] = round(ev, 2)
        result["ev_ebitda"] = round(ev / float(ebitda.value), 2)
        result["ev_ebitda_basis_year"] = year
        result["ev_ebitda_note"] = (
            f"Dette financière nette {year} ({float(net_debt.value):,.0f} MAD) + "
            f"capitalisation actuelle — l'EBITDA date de {year} (dernier disponible), "
            f"pas de l'exercice en cours."
        )
    else:
        result["ev_ebitda"] = None
        result["ev_ebitda_note"] = "Aucune année avec dette nette ET EBITDA disponibles simultanément."

    # --- Altman Z-score ------------------------------------------------- #
    candidate_years = sorted(set(
        FinancialMetric.objects.filter(reliable=True, year__gte=2007).values_list("year", flat=True)
    ), reverse=True)
    z_year, z_rows = None, None
    for year in candidate_years:
        rows = {m: _reliable_for_year(m, year) for m in _Z_SCORE_METRICS}
        if all(rows.values()):
            z_year, z_rows = year, rows
            break

    if z_year:
        wc = float(z_rows["current_assets"].value) - float(z_rows["current_liabilities"].value)
        re_ = float(z_rows["retained_earnings"].value)
        ebit = float(z_rows["ebit"].value)
        ta = float(z_rows["assets"].value)
        eq = float(z_rows["equity"].value)
        sales = float(z_rows["revenue"].value)
        total_liabilities = ta - eq  # accounting identity, not the narrower "liabilities" metric
        mve = market_cap if market_cap else eq  # book equity fallback if market cap unavailable
        z = (1.2 * (wc / ta) + 1.4 * (re_ / ta) + 3.3 * (ebit / ta)
             + 0.6 * (mve / total_liabilities) + 1.0 * (sales / ta))
        result["altman_z"] = round(z, 2)
        result["altman_z_basis_year"] = z_year
        result["altman_z_zone"] = ("sécurité" if z > 2.99 else "grise" if z > 1.81 else "détresse")
        result["altman_z_note"] = (
            f"Calculé sur les données bilancielles de {z_year} avec la capitalisation "
            f"{'boursière actuelle' if market_cap else 'comptable (capitalisation boursière indisponible)'}."
        )
    else:
        # Report exactly what's missing on the most recent year, so the agent
        # can say WHY rather than just "indisponible".
        latest_year = candidate_years[0] if candidate_years else None
        missing = [m for m in _Z_SCORE_METRICS if latest_year and not _reliable_for_year(m, latest_year)]
        result["altman_z"] = None
        result["altman_z_note"] = (
            f"Aucune année n'a les 7 indicateurs requis réunis simultanément. "
            f"Sur {latest_year}, il manque : {', '.join(missing) if missing else 'plusieurs indicateurs'}. "
            f"'retained_earnings' (réserves/report à nouveau) est le plus rare — la plupart des "
            f"rapports HPS ne l'isolent pas comme ligne distincte."
        )
    return result
