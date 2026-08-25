"""Deterministic comparison of a prior exercise across two report vintages.

Annual reports repeat the previous year's figures in comparative columns. Those
columns live in Qdrant table chunks but are not separate ``FinancialMetric``
rows, because the structured KPI store records the report's primary exercise.
This module bridges that gap without asking an LLM to rediscover the numbers.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from documents.models import Document, FinancialMetric


_METRIC_LABELS = {
    "revenue": ("Chiffre d'affaires", {"chiffresdaffaires", "chiffredaffaires"}),
    "net_income": (
        "Résultat net",
        {
            "resultatnetpartdugroupe",
            "resultatnetdelensembleconsolide",
            "resultatnet",
        },
    ),
    "ebitda": ("EBITDA", {"ebitda"}),
    "ebit": ("Résultat d'exploitation", {"resultatdexploitation"}),
    "depreciation_amortization": (
        "Dotations aux amortissements",
        {
            "dotationsdexploitation",
            "dotationsauxamortissements",
            "dotationsauxamortissementsetprovisions",
        },
    ),
    "assets": ("Total actif", {"totaldelactif", "totalactif"}),
    "liabilities": (
        "Dettes financières à long terme",
        {"dettesfinancieresalongterme"},
    ),
    "equity": (
        "Capitaux propres",
        {"totalcapitauxpropres", "capitauxproprespartdugroupe"},
    ),
    "cash": ("Disponibilités", {"disponibilites"}),
    "cash_flow": (
        "Flux de trésorerie",
        {
            "fluxdetresorerie",
            "fluxnetdetresorerie",
            "fluxnetdetresorerieliesalactivite",
            "fluxnetdetresorerieliealactivite",
            "fluxnetdetresoreriegenereparlactivite",
            "fluxnetdetresorerieprovenantdesactivitesoperationnelles",
            "variationdelatresorerie",
            "variationdetresorerie",
        },
    ),
    "current_assets": ("Actif circulant", {"actifcirculant"}),
    "current_liabilities": ("Passif circulant", {"passifcirculant"}),
    "retained_earnings": ("Réserves consolidées", {"reservesconsolidees"}),
    "working_capital": (
        "Fonds de roulement",
        {"fondsderoulement", "fondsderoulementnetglobal"},
    ),
    "net_debt": (
        "Dette nette",
        {"dettenette", "dettefinancierenette", "endettementnet"},
    ),
    "roe": ("ROE", {"roe", "rentabilitedescapitauxpropres"}),
    "roa": ("ROA", {"roa", "rentabilitedelactif", "rentabilitedesactifs"}),
    "operating_margin": (
        "Marge opérationnelle",
        {"margedexploitation", "margeoperationnelle"},
    ),
    "net_margin": ("Marge nette", {"margenette"}),
    "ebitda_margin": ("Marge EBITDA", {"margeebitda"}),
}

_RATIO_METRICS = {
    "roe", "roa", "operating_margin", "net_margin", "ebitda_margin",
}
_DERIVATION_INPUTS = {
    "ebitda": {"ebit", "depreciation_amortization"},
    "roe": {"net_income", "equity"},
    "roa": {"net_income", "assets"},
    "operating_margin": {"ebit", "revenue"},
    "net_margin": {"net_income", "revenue"},
    "ebitda_margin": {"ebit", "depreciation_amortization", "revenue"},
    "working_capital": {"current_assets", "current_liabilities"},
    "net_debt": {"liabilities", "cash"},
}
_FINANCIAL_SECTIONS = [
    "income_statement", "balance_sheet", "cash_flow", "key_figures",
]


@dataclass(frozen=True)
class ComparativeValue:
    metric: str
    value: float
    page: int | None
    quote: str
    unit: str = "MAD"
    source_mode: str = "qdrant_table"
    basis: str = "published"


@dataclass(frozen=True)
class ReportVintageRequest:
    exercise_year: int
    older_report_year: int
    newer_report_year: int


_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_REPORT_YEAR_RE = re.compile(
    r"\b(?:rapport|document)\w*"
    r"(?:\s+(?:financier|annuel|semestriel|int[ée]rim|de\s+gestion)){0,3}"
    r"\s*(?:de|du|d['’])?\s*((?:19|20)\d{2})\b",
    re.I,
)
_REPORT_YEAR_PAIR_RE = re.compile(
    r"\b(?:rapport|document)\w*"
    r"(?:\s+(?:financier|annuel|semestriel|int[ée]rim|de\s+gestion)){0,3}"
    r"\s*(?:de|du|d['’])?\s*((?:19|20)\d{2})"
    r"\s*(?:et|,|/|vs\.?|versus)\s*"
    r"(?:le\s+)?(?:(?:rapport|document)\w*\s*(?:de|du|d['’])?\s*)?"
    r"((?:19|20)\d{2})\b",
    re.I,
)


def parse_report_vintage_request(question: str) -> ReportVintageRequest | None:
    """Separate the fiscal exercise from the two publication vintages.

    Examples:
    - exercise 2023, reports 2023 and 2024;
    - exercise 2022, reports 2023 and 2024;
    - exercise 2023 in report 2024 (report 2023 is implied as baseline).
    """
    clean = question or ""
    all_years = list(dict.fromkeys(int(year) for year in _YEAR_RE.findall(clean)))
    explicit_reports = list(dict.fromkeys(
        int(year) for year in _REPORT_YEAR_RE.findall(clean)
    ))
    for first, second in _REPORT_YEAR_PAIR_RE.findall(clean):
        explicit_reports.extend((int(first), int(second)))
    explicit_reports = list(dict.fromkeys(explicit_reports))

    if len(explicit_reports) >= 2:
        report_years = sorted(explicit_reports[-2:])
        exercise_candidates = [
            year for year in all_years if year not in set(report_years)
        ]
        exercise_year = exercise_candidates[0] if exercise_candidates else report_years[0]
    elif len(explicit_reports) == 1:
        stated_report = explicit_reports[0]
        exercise_candidates = [year for year in all_years if year != stated_report]
        if not exercise_candidates:
            return None
        exercise_year = exercise_candidates[0]
        report_years = sorted((exercise_year, stated_report))
    else:
        return None

    if report_years[0] == report_years[1]:
        return None
    return ReportVintageRequest(
        exercise_year=exercise_year,
        older_report_year=report_years[0],
        newer_report_year=report_years[1],
    )


def _normalize(value: str) -> str:
    value = "".join(
        char for char in unicodedata.normalize("NFKD", value or "")
        if not unicodedata.combining(char)
    ).lower()
    return re.sub(r"[^a-z0-9]", "", value)


def report_metrics_in_question(question: str) -> set[str]:
    """Recognize every report-comparison KPI, including non-router aliases."""
    normalized = _normalize(question)
    matches = set()
    # Specific labels must win over broad substrings: "actif circulant" is not
    # the same KPI as "total actif", and "marge EBITDA" is not EBITDA.
    ordered = sorted(
        _METRIC_LABELS.items(),
        key=lambda item: max(
            [len(_normalize(item[1][0]))] + [len(alias) for alias in item[1][1]]
        ),
        reverse=True,
    )
    occupied = []
    for metric, (label, aliases) in ordered:
        terms = {_normalize(label), *aliases}
        spans = [
            (normalized.find(term), normalized.find(term) + len(term))
            for term in terms
            if term and normalized.find(term) >= 0
        ]
        if not spans:
            continue
        start, end = min(spans, key=lambda span: (span[0], -(span[1] - span[0])))
        if any(start >= left and end <= right for left, right in occupied):
            continue
        matches.add(metric)
        occupied.append((start, end))
    return matches


def _parse_number(value: str) -> float | None:
    clean = (value or "").strip()
    if not clean or clean == "-":
        return None
    negative = clean.startswith("-")
    clean = clean.lstrip("-").replace("\u00a0", "").replace(" ", "")
    clean = re.sub(r"(?i)(?:m|md)?mad|dh|dirhams?", "", clean)
    if "%" in clean:
        clean = clean.replace("%", "").replace(",", ".")
    else:
        if clean.count(".") > 1 and "," not in clean:
            clean = clean.replace(".", "")
        elif clean.count(",") == 1 and "." not in clean:
            clean = clean.replace(",", ".")
        else:
            clean = clean.replace(",", "")
    try:
        parsed = float(clean)
    except ValueError:
        return None
    return -parsed if negative else parsed


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _amount_scale(text: str) -> float:
    folded = _normalize(text)
    if "enmilliers" in folded:
        return 1_000.0
    if "enmillions" in folded or "enmmad" in folded:
        return 1_000_000.0
    return 1.0


def extract_comparative_values(
    chunks: list[dict],
    exercise_year: int,
    metric_names: set[str] | None = None,
) -> dict[str, ComparativeValue]:
    """Extract known KPI rows from the non-proforma comparative-year column."""
    label_to_metric = {
        normalized: metric
        for metric, (_, labels) in _METRIC_LABELS.items()
        for normalized in labels
    }
    found: dict[str, ComparativeValue] = {}
    priorities: dict[str, tuple[bool, bool, bool, int]] = {}
    year_token = str(exercise_year)
    wanted = set(metric_names or _METRIC_LABELS)

    for chunk in chunks:
        lines = [line for line in (chunk.get("content_text") or "").splitlines() if line.strip().startswith("|")]
        if len(lines) < 2:
            continue
        active_columns: list[tuple[int, str]] = []
        report_year = chunk.get("year")
        scale = _amount_scale(chunk.get("content_text") or "")

        for line in lines:
            cells = _table_cells(line)
            if not cells or all(re.fullmatch(r"[-: ]*", cell) for cell in cells):
                continue
            year_columns = [
                (index, "proforma" if "proforma" in cell.lower() else "published")
                for index, cell in enumerate(cells)
                if year_token in cell
            ]
            if year_columns:
                active_columns = year_columns
                continue
            metric = label_to_metric.get(_normalize(cells[0]))
            if not metric or metric not in wanted:
                continue
            candidate_columns = active_columns
            # Some OCR chunks lose their header while retaining the complete
            # statement rows. Annual statements are current year in column 1 and
            # previous exercise in column 2, so the document metadata recovers
            # the intended column without asking a model to guess.
            if not candidate_columns:
                if report_year == exercise_year and len(cells) > 1:
                    candidate_columns = [(1, "published")]
                elif report_year == exercise_year + 1 and len(cells) > 2:
                    candidate_columns = [(2, "published")]
            for year_column, basis in candidate_columns:
                if year_column >= len(cells):
                    continue
                value = _parse_number(cells[year_column])
                if value is None:
                    continue
                if metric == "depreciation_amortization":
                    value = abs(value)
                unit = "%" if metric in _RATIO_METRICS else "MAD"
                if unit == "MAD":
                    value *= scale
                section_type = chunk.get("section_type") or ""
                priority = (
                    chunk.get("scope") != "consolidated",
                    section_type not in {"income_statement", "balance_sheet", "cash_flow", "key_figures"},
                    basis == "proforma",
                    chunk.get("page_number") or 10_000,
                )
                # Prefer consolidated statements, then statement sections and
                # published columns. A pro-forma value is retained only when no
                # published comparative exists, and its basis remains explicit.
                if metric not in priorities or priority < priorities[metric]:
                    priorities[metric] = priority
                    found[metric] = ComparativeValue(
                        metric,
                        value,
                        chunk.get("page_number"),
                        line.strip(),
                        unit=unit,
                        source_mode="qdrant_table",
                        basis=basis,
                    )
    return found


def _table_chunks(document_id: int) -> list[dict]:
    client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    collection = os.environ.get("QDRANT_COLLECTION", "report_chunks_v2")
    query_filter = Filter(must=[
        FieldCondition(key="document_id", match=MatchValue(value=document_id)),
        FieldCondition(key="is_table", match=MatchValue(value=True)),
    ])
    chunks = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=query_filter,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        chunks.extend(point.payload or {} for point in points)
        if offset is None:
            break
    return chunks


def _annual_document(report_year: int) -> Document | None:
    candidates = list(Document.objects.filter(
        year=report_year,
        document_type=Document.DocumentType.ANNUAL_REPORT,
        status=Document.Status.INGESTED,
    ))
    if not candidates:
        return None
    return min(candidates, key=lambda doc: (doc.language != Document.Language.FRENCH, doc.id))


def _baseline_metrics(report_year: int, exercise_year: int) -> dict[str, FinancialMetric]:
    rows = FinancialMetric.objects.filter(
        document__year=report_year,
        document__document_type=Document.DocumentType.ANNUAL_REPORT,
        year=exercise_year,
        reliable=True,
        extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
        metric_name__in=_METRIC_LABELS,
    ).select_related("document")
    grouped: dict[str, list[FinancialMetric]] = {}
    for row in rows:
        grouped.setdefault(row.metric_name, []).append(row)
    return {
        metric: min(items, key=lambda row: (row.document.language != Document.Language.FRENCH, row.document_id))
        for metric, items in grouped.items()
    }


@lru_cache(maxsize=1)
def _hybrid_retriever():
    from documents.services.retrieval import HybridRetriever

    return HybridRetriever()


def _retrieve_missing_values(
    document: Document,
    exercise_year: int,
    metric_names: set[str],
) -> tuple[dict[str, ComparativeValue], list[dict]]:
    """Run hybrid retrieval inside one exact report for unresolved KPI."""
    if not metric_names:
        return {}, []
    query_labels = " ; ".join(_METRIC_LABELS[name][0] for name in sorted(metric_names))
    query = f"{query_labels} exercice {exercise_year} états financiers consolidés"
    try:
        hits = _hybrid_retriever().search(
            query=query,
            top_k=min(40, max(12, len(metric_names) * 3)),
            document_ids=[document.id],
            section_types=_FINANCIAL_SECTIONS,
        )
        if not hits:
            hits = _hybrid_retriever().search(
                query=query,
                top_k=min(40, max(12, len(metric_names) * 3)),
                document_ids=[document.id],
            )
    except Exception:
        return {}, []

    values = extract_comparative_values(hits, exercise_year, metric_names)
    for metric, value in list(values.items()):
        values[metric] = ComparativeValue(
            metric=value.metric,
            value=value.value,
            page=value.page,
            quote=value.quote,
            unit=value.unit,
            source_mode="hybrid_retrieval",
            basis=value.basis,
        )
    candidates = [
        {
            "document_id": hit.get("document_id"),
            "page": hit.get("page_number"),
            "year": hit.get("year") or document.year,
            "source": document.title,
            "quote": (hit.get("content_text") or "")[:1500],
            "section": hit.get("section"),
            "verified": False,
            "evidence_status": "candidate",
            "candidate_for": sorted(metric_names - set(values)),
        }
        for hit in hits[:3]
        if hit.get("page_number") is not None
    ]
    return values, candidates


def _derived_value(metric: str, values: dict[str, ComparativeValue]) -> ComparativeValue | None:
    required = _DERIVATION_INPUTS.get(metric)
    if not required or not required.issubset(values):
        return None
    inputs = {name: values[name] for name in required}
    raw = {name: value.value for name, value in inputs.items()}
    try:
        if metric == "ebitda":
            result = raw["ebit"] + abs(raw["depreciation_amortization"])
        elif metric == "roe":
            result = raw["net_income"] / raw["equity"] * 100
        elif metric == "roa":
            result = raw["net_income"] / raw["assets"] * 100
        elif metric == "operating_margin":
            result = raw["ebit"] / raw["revenue"] * 100
        elif metric == "net_margin":
            result = raw["net_income"] / raw["revenue"] * 100
        elif metric == "ebitda_margin":
            result = (raw["ebit"] + abs(raw["depreciation_amortization"])) / raw["revenue"] * 100
        elif metric == "working_capital":
            result = raw["current_assets"] - raw["current_liabilities"]
        elif metric == "net_debt":
            result = raw["liabilities"] - raw["cash"]
        else:
            return None
    except ZeroDivisionError:
        return None
    ordered = sorted(inputs.items())
    page = next((value.page for _, value in ordered if value.page is not None), None)
    basis = "proforma" if any(value.basis == "proforma" for value in inputs.values()) else "published"
    formula = "; ".join(f"{name}={value.value}" for name, value in ordered)
    return ComparativeValue(
        metric=metric,
        value=result,
        page=page,
        quote=f"Calcul déterministe à partir de preuves du même rapport : {formula}",
        unit="%" if metric in _RATIO_METRICS else "MAD",
        source_mode="derived",
        basis=basis,
    )


def _values_in_report(
    document: Document,
    exercise_year: int,
    metric_names: set[str] | None = None,
) -> tuple[dict[str, ComparativeValue], dict]:
    """Return one exercise's values exactly as stated or derivable in one report."""
    requested = set(metric_names or _METRIC_LABELS)
    collection_metrics = set(requested)
    for metric in requested:
        collection_metrics.update(_DERIVATION_INPUTS.get(metric, set()))

    structured = {}
    if document.year == exercise_year:
        for metric, row in _baseline_metrics(document.year, exercise_year).items():
            if metric not in collection_metrics:
                continue
            structured[metric] = ComparativeValue(
                metric=metric,
                value=float(row.value),
                page=row.page_reference,
                quote=row.source_text or "",
                unit="%" if metric in _RATIO_METRICS else "MAD",
                source_mode=(
                    "derived" if row.extraction_method == FinancialMetric.Method.COMPUTED
                    else "structured_db"
                ),
            )

    # For vintage comparisons, the exact financial-statement row is more
    # semantically precise than a generic KPI row (e.g. consolidated revenue vs
    # another revenue perimeter). Therefore exact table evidence overrides DB.
    table_values = extract_comparative_values(
        _table_chunks(document.id), exercise_year, collection_metrics
    )
    values = {**structured, **table_values}
    unresolved = collection_metrics - set(values)
    retrieval_attempted = set(unresolved)
    retrieved, candidates = _retrieve_missing_values(document, exercise_year, unresolved)
    values.update(retrieved)

    for metric in requested:
        # Recompute a previously stored derived KPI from the exact components
        # selected in this report. This prevents an older computed DB row from
        # carrying a stale perimeter into a report-vintage comparison. Explicit
        # KPI lines found in the report remain authoritative and are not replaced.
        if metric not in values or values[metric].source_mode == "derived":
            derived = _derived_value(metric, values)
            if derived:
                values[metric] = derived

    return (
        {metric: value for metric, value in values.items() if metric in requested},
        {
            "report_year": document.year,
            "exercise_year": exercise_year,
            "requested": sorted(requested),
            "structured": sorted(metric for metric in requested if metric in structured),
            "qdrant_table": sorted(
                metric for metric in requested
                if metric in values and values[metric].source_mode == "qdrant_table"
            ),
            "hybrid_retrieval": sorted(
                metric for metric in requested
                if metric in values and values[metric].source_mode == "hybrid_retrieval"
            ),
            "retrieval_attempted": sorted(
                metric for metric in requested if metric in retrieval_attempted
            ),
            "derived": sorted(
                metric for metric in requested
                if metric in values and values[metric].source_mode == "derived"
            ),
            "missing": sorted(requested - set(values)),
            "candidates": candidates,
        },
    )


def compare_report_vintages(
    newer_report_year: int,
    older_report_year: int,
    exercise_year: int | None = None,
    metric_names: set[str] | None = None,
) -> dict | None:
    """Compare one fiscal exercise as stated in two annual-report vintages."""
    exercise_year = exercise_year or older_report_year
    newer_document = _annual_document(newer_report_year)
    older_document = _annual_document(older_report_year)
    if not newer_document or not older_document:
        return None

    requested = set(metric_names or _METRIC_LABELS)
    newer_values, newer_audit = _values_in_report(newer_document, exercise_year, requested)
    older_values, older_audit = _values_in_report(older_document, exercise_year, requested)
    rows = []
    sources = []
    seen_sources = set()

    for metric, (label, _) in _METRIC_LABELS.items():
        if metric not in requested:
            continue
        newer_value = newer_values.get(metric)
        older_value = older_values.get(metric)
        if not newer_value or not older_value:
            continue
        old = older_value.value
        difference = newer_value.value - old
        tolerance = 0.01 if metric in _RATIO_METRICS else max(1.0, abs(old) * 1e-9)
        rows.append({
            "metric": metric,
            "label": label,
            "newer_value": newer_value.value,
            "older_value": old,
            "difference": difference,
            "matches": abs(difference) <= tolerance,
            "newer_page": newer_value.page,
            "older_page": older_value.page,
            "unit": newer_value.unit,
            "newer_source_mode": newer_value.source_mode,
            "older_source_mode": older_value.source_mode,
            "newer_basis": newer_value.basis,
            "older_basis": older_value.basis,
        })
        for document, page, quote in (
            (newer_document, newer_value.page, newer_value.quote),
            (older_document, older_value.page, older_value.quote),
        ):
            key = (document.id, page)
            if key in seen_sources:
                continue
            seen_sources.add(key)
            sources.append({
                "document_id": document.id,
                "page": page,
                "year": document.year,
                "source": document.title,
                "quote": quote or "",
                "section": "États financiers comparatifs",
                "verified": True,
            })

    return {
        "newer_document": newer_document,
        "older_document": older_document,
        "exercise_year": exercise_year,
        "rows": rows,
        "sources": sources,
        "audit": {"newer": newer_audit, "older": older_audit},
    }


def _format_value(value: float, unit: str = "MAD") -> str:
    if unit == "%":
        return f"{value:.2f} %".replace(".", ",")
    if abs(value) < 1_000_000:
        return f"{value:,.0f} MAD".replace(",", " ")
    return f"{value / 1_000_000:,.1f} M MAD".replace(",", " ").replace(".", ",")


def format_report_comparison(result: dict) -> str:
    rows = result["rows"]
    newer_year = result["newer_document"].year
    older_year = result["older_document"].year
    lines = [
        f"J'ai comparé les valeurs de l'exercice **{result['exercise_year']}** reprises dans le "
        f"rapport {newer_year} avec celles du rapport {older_year}.",
        "",
        f"| Indicateur | Rapport {newer_year}, exercice {result['exercise_year']} | "
        f"Rapport {older_year}, exercice {result['exercise_year']} | Écart |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        difference = "0" if row["matches"] else _format_value(row["difference"], row.get("unit", "MAD"))
        lines.append(
            f"| {row['label']} | {_format_value(row['newer_value'], row.get('unit', 'MAD'))} | "
            f"{_format_value(row['older_value'], row.get('unit', 'MAD'))} | {difference} |"
        )
    matching = sum(row["matches"] for row in rows)
    lines.extend([
        "",
        f"**Conclusion :** {matching} indicateur(s) sur {len(rows)} correspondent exactement. "
        + ("Aucun écart n'a été détecté sur les KPI comparables indexés."
           if matching == len(rows)
           else "Les lignes avec un écart doivent être contrôlées dans les aperçus source."),
        "",
        "La comparaison porte sur les KPI structurés communs aux deux rapports; elle ne prétend pas "
        "comparer chaque ligne de toutes les annexes.",
    ])
    return "\n".join(lines)
