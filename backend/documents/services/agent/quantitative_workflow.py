"""Deterministic workflow for quantitative questions and chart requests.

The LLM may help interpret an unknown question, but it must not choose the
years, retrieve figures, perform arithmetic, or invent chart inputs. This
module handles the common financial-chart path without an LLM call:

    parse request -> resolve years -> read validated KPI rows -> validate
    -> wait for chart choices -> render chart -> return cited series
"""

import re

from documents.models import FinancialMetric
from documents.services.agent.tools import (
    _canonical_metric,
    chart_tool,
    financial_series_tool,
    valuation_tool,
)


CHART_KEYWORDS = re.compile(
    r"graphique|graphe|diagramme|chart|visualis|camembert|courbe|histogramme|"
    r"\bbarres?\b|\bbar\b|\bpie\b|\baire\b|\barea\b|"
    r"\blines?\s+charts?\b|\bgraphiques?\s+en\s+lignes?\b|\bhorizontal\s+bar",
    re.IGNORECASE,
)
COLOR_WORDS = re.compile(
    r"\b(rouges?|bleus?|bleues?|verts?|vertes?|oranges?|violets?|violettes?|"
    r"gris|grise|grises|noirs?|noires?|jaunes?|turquoises?|"
    r"red|blue|green|purple|gray|grey|black|yellow|teal)\b",
    re.IGNORECASE,
)
COLOR_ALIASES = {
    "red": "rouge", "blue": "bleu", "green": "vert", "purple": "violet",
    "gray": "gris", "grey": "gris", "black": "noir", "yellow": "jaune",
    "teal": "turquoise",
    "rouges": "rouge", "bleus": "bleu", "bleue": "bleu", "bleues": "bleu",
    "verts": "vert", "verte": "vert", "vertes": "vert", "oranges": "orange",
    "violets": "violet", "violette": "violet", "violettes": "violet", "grise": "gris",
    "grises": "gris", "noirs": "noir", "noire": "noir", "noires": "noir",
    "jaunes": "jaune", "turquoises": "turquoise",
}
VALUATION_KEYWORDS = re.compile(r"ev\s*/?\s*ebitda|altman|score\s+z|z-score", re.IGNORECASE)

_COUNT_WORDS = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4,
    "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
    "dix": 10, "onze": 11, "douze": 12, "treize": 13,
    "quatorze": 14, "quinze": 15, "seize": 16, "vingt": 20,
}
_LATEST_COUNT_RE = re.compile(
    r"\b(\d{1,2}|un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|"
    r"onze|douze|treize|quatorze|quinze|seize|vingt)\s+"
    r"(?:derni\w+|ans?|ann\w+|exercices?)\b|"
    r"\b(?:last|latest|previous)\s+(\d{1,2})\s+years?\b",
    re.IGNORECASE,
)

CHART_METRIC_LABELS = {
    "revenue": "Chiffre d'affaires (MAD)",
    "net_income": "Résultat net (MAD)",
    "ebitda": "EBITDA (MAD)",
    "ebit": "Résultat d'exploitation (MAD)",
    "assets": "Total actif (MAD)",
    "liabilities": "Dettes financières (MAD)",
    "equity": "Capitaux propres (MAD)",
    "net_debt": "Dette nette (MAD)",
    "roe": "ROE (%)",
    "roa": "ROA (%)",
    "operating_margin": "Marge d'exploitation (%)",
    "net_margin": "Marge nette (%)",
    "ebitda_margin": "Marge EBITDA (%)",
}


def parse_chart_request(question):
    """Return explicit chart choices; missing choices remain ``None``."""
    q = (question or "").lower()
    if not CHART_KEYWORDS.search(q):
        return None

    if "horizont" in q or re.search(r"horizontal\s+bar", q):
        chart_type = "bar_horizontal"
    elif re.search(
        r"\bcourbes?\b|\bgraphiques?\s+en\s+lignes?\b|\blines?\s+charts?\b",
        q,
    ):
        chart_type = "line"
    elif re.search(r"\b(camembert|pie)\b", q):
        chart_type = "pie"
    elif re.search(r"\b(aire|area)\b", q):
        chart_type = "area"
    elif re.search(r"\bbarres?\b|\bhistogramme\b|\bbar\b", q):
        chart_type = "bar"
    else:
        # "Fais-moi un graphique" is incomplete. Do not silently choose bars.
        chart_type = None

    colors = [COLOR_ALIASES.get(match.group(1).lower(), match.group(1).lower())
              for match in COLOR_WORDS.finditer(q)]
    return {
        "chart_type": chart_type,
        "colors": colors,
        "color": colors[0] if colors else None,
    }


def extract_latest_year_count(question):
    """Return an explicit latest-year count, including French words."""
    match = _LATEST_COUNT_RE.search(question or "")
    if not match:
        return None
    raw = (match.group(1) or match.group(2)).lower()
    return int(raw) if raw.isdigit() else _COUNT_WORDS.get(raw)


def resolve_years(question, metric_key):
    """Resolve an explicit range or exactly N latest reliable years."""
    q = (question or "").lower()
    range_match = re.search(
        r"(?:entre|de|between)\s*(20\d{2})\s*(?:et|and|a|à|to|[-–])\s*(20\d{2})",
        q,
    )
    if range_match:
        first, last = map(int, range_match.groups())
        if first <= last and last - first <= 30:
            return list(range(first, last + 1))
        return None

    count = extract_latest_year_count(q)
    if count is not None:
        if not 1 <= count <= 20 or not metric_key:
            return None
        latest = (
            FinancialMetric.objects.filter(
                metric_name=metric_key,
                reliable=True,
                extraction_method__in=[
                    FinancialMetric.Method.LLM,
                    FinancialMetric.Method.COMPUTED,
                ],
            )
            .order_by("-year")
            .values_list("year", flat=True)
            .first()
        )
        if latest is None:
            return None
        # "Five latest years" means a consecutive calendar window. Missing
        # data is reported later; it must never be replaced by an older year.
        return list(range(latest - count + 1, latest + 1))

    explicit_year = re.search(r"\b(20\d{2})\b", q)
    return [int(explicit_year.group(1))] if explicit_year else None


def _parse_number(text):
    """Parse report-style values such as ``1 204,3 M MAD`` into MAD."""
    raw = (text or "").lower().replace("\u202f", " ").strip()
    multiplier = 1
    if re.search(r"\b(md|milliard|milliards|bn)\b", raw):
        multiplier = 1_000_000_000
    elif re.search(r"\b(m|mm|million|millions)\b", raw):
        multiplier = 1_000_000
    elif re.search(r"\b(k|millier|milliers)\b", raw):
        multiplier = 1_000
    cleaned = re.sub(r"[^\d,.-]", "", raw)
    if not cleaned:
        return None
    if "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


def _history_series(history):
    """Recover the previous cited table for a follow-up chart choice."""
    previous = next(
        (message for message in reversed(history or []) if message.get("role") == "assistant"),
        None,
    )
    if not previous:
        return None
    rows = []
    for line in previous.get("content", "").splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2 or all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    if len(rows) < 2:
        return None

    labels, values = [], []
    for row in rows[1:]:
        value = _parse_number(row[1])
        if value is None or not row[0].strip("*_` "):
            continue
        labels.append(row[0].strip("*_` "))
        values.append(value)
    if not labels or len(labels) != len(values):
        return None
    title = rows[0][1].strip("*_` ") if len(rows[0]) > 1 else "Graphique financier"
    return {
        "labels": labels,
        "values": values,
        "title": title,
        "ylabel": title,
        "sources": previous.get("sources") or [],
    }


def _sources(series):
    return [
        {
            "document_id": entry.get("document_id"),
            "page": entry.get("page"),
            "year": entry.get("year"),
            "source": entry.get("source"),
            "quote": entry.get("quote", ""),
            "section": entry.get("section"),
            "verified": bool(entry.get("verified")),
        }
        for entry in series
        if entry.get("document_id") is not None and entry.get("page") is not None
    ]


def _series_answer(series, title, missing=None):
    lines = [
        f"**Données disponibles pour {title} :**",
        "",
        f"| Année | {title} | Source |",
        "|---:|---:|---|",
    ]
    for entry in series:
        source = entry.get("source") or "Rapport HPS"
        if entry.get("page"):
            source += f", p. {entry['page']}"
        if "(%)" in title:
            value = f"{float(entry['value']):.2f}".replace(".", ",") + " %"
        else:
            value = f"{float(entry['value']) / 1_000_000:,.1f}".replace(",", " ").replace(".", ",") + " M MAD"
        lines.append(f"| {entry['year']} | {value} | {source} |")
    if missing:
        lines.extend(("", f"Donnée non disponible pour : {', '.join(map(str, missing))}."))
    else:
        lines.extend(("", "Choisissez le type de graphique et une couleur pour chaque année."))
    return "\n".join(lines)


def _render_from_history(details, history):
    series = _history_series(history)
    if not series or not details.get("chart_type") or not details.get("colors"):
        return None
    if len(details["colors"]) > 1 and len(details["colors"]) < len(series["labels"]):
        return None
    # A single explicit colour applies to the complete historical series.
    # Passing it as a one-item ``colors`` list makes the chart renderer expect
    # one colour per label and sends the user back to the picker. Keep this
    # follow-up path consistent with the direct KPI chart path below.
    chart_colors = details["colors"] if len(details["colors"]) > 1 else None
    chart = chart_tool(
        chart_type=details["chart_type"],
        labels=series["labels"],
        values=series["values"],
        title=series["title"],
        ylabel=series["ylabel"],
        color=details["color"],
        colors=chart_colors,
    )
    if chart.get("error"):
        return None
    return {
        "answer": f"Voici le graphique généré à partir du tableau précédent :\n\n![Graphique]({chart['path']})",
        "tool": {"name": "chart_tool", "args": {**details, **series}},
        "series": series,
        "sources": series.get("sources", []),
        "chart_choice_needed": False,
    }


def _valuation_answer(series):
    lines = [
        "**Indicateurs de valorisation et de solidité financière :**",
        "",
        "| Indicateur | Valeur |",
        "|---|---:|",
    ]
    for entry in series:
        suffix = "x" if entry["label"] == "EV/EBITDA" else ""
        lines.append(f"| {entry['label']} | {entry['value']:.2f}{suffix} |")
    lines.extend(("", "Choisissez le type de graphique et une couleur pour chaque indicateur."))
    return "\n".join(lines)


def _run_valuation_chart_workflow(details, question, history):
    """Build a chart from the single valuation tool without an agent round-trip."""
    if not details.get("chart_type") and not VALUATION_KEYWORDS.search(question):
        return _render_from_history(details, history)

    if VALUATION_KEYWORDS.search(question):
        valuation = valuation_tool()
        if valuation.get("error"):
            return {
                "answer": valuation["error"],
                "tool": {"name": "valuation_tool", "args": {}},
                "series": {"labels": [], "values": [], "title": "Valorisation HPS", "ylabel": "Valeur"},
                "sources": [],
                "chart_choice_needed": False,
            }
        entries = []
        if valuation.get("ev_ebitda") is not None:
            entries.append({"label": "EV/EBITDA", "value": float(valuation["ev_ebitda"])})
        if valuation.get("altman_z") is not None:
            entries.append({"label": "Altman Z", "value": float(valuation["altman_z"])})
        if not entries:
            return {
                "answer": "Les indicateurs EV/EBITDA et Altman Z ne sont pas disponibles.",
                "tool": {"name": "valuation_tool", "args": {}},
                "series": {"labels": [], "values": [], "title": "Valorisation HPS", "ylabel": "Valeur"},
                "sources": [],
                "chart_choice_needed": False,
            }
        series = {
            "labels": [entry["label"] for entry in entries],
            "values": [entry["value"] for entry in entries],
            "title": "Valorisation et solidité financière de HPS",
            "ylabel": "Multiple / score",
            "entries": entries,
        }
        tool = {"name": "valuation_tool", "args": {}}
    else:
        previous = _history_series(history)
        if not previous:
            return None
        series = previous
        tool = {"name": "chart_tool", "args": {}}

    colors = details.get("colors") or []
    chart_type = details.get("chart_type")
    if not chart_type or not colors:
        answer = _valuation_answer(series["entries"]) if series.get("entries") else (
            f"**Données disponibles pour {series['title']} :**\n\n"
            + "\n".join(f"- {label} : {value}" for label, value in zip(series["labels"], series["values"]))
            + "\n\nChoisissez le type de graphique et une couleur pour chaque indicateur."
        )
        return {
            "answer": answer,
            "tool": tool,
            "series": series,
            "sources": [],
            "chart_choice_needed": True,
        }

    chart = chart_tool(
        chart_type=chart_type,
        labels=series["labels"],
        values=series["values"],
        title=series["title"],
        ylabel=series["ylabel"],
        color=details.get("color"),
        colors=colors if len(colors) > 1 else None,
    )
    if chart.get("error"):
        return {
            "answer": f"Impossible de générer le graphique : {chart['error']}",
            "tool": tool,
            "series": series,
            "sources": [],
            "chart_choice_needed": False,
        }
    return {
        "answer": f"Voici le graphique de {series['title']} :\n\n![Graphique]({chart['path']})",
        "tool": {"name": "chart_tool", "args": {**details, **series}},
        "series": series,
        "sources": [],
        "chart_choice_needed": False,
    }


def run_chart_workflow(question, history=None):
    """Run the no-LLM chart path, or return ``None`` for the general agent."""
    details = parse_chart_request(question)
    if not details:
        return None

    if VALUATION_KEYWORDS.search(question):
        return _run_valuation_chart_workflow(details, question, history)

    # Follow-ups such as "barres, rouge, bleu, vert" reuse the previous table
    # and never ask the retriever or the LLM to rediscover its values.
    if not _canonical_metric(question):
        return _render_from_history(details, history)

    metric_key = _canonical_metric(question)
    years = resolve_years(question, metric_key)
    if not years:
        # A generic request such as "un graphe pour le chiffredaffaires" has a
        # clear KPI but no period. Use the five latest consecutive years rather
        # than dropping into the general LLM, which would ask what company this
        # HPS-specific application is about.
        years = resolve_years("les cinq dernières années", metric_key)
    if not years:
        return None

    title = CHART_METRIC_LABELS.get(metric_key, "Donnée financière (MAD)")
    # Same DB-first contract as every KPI path. Missing years trigger focused
    # hybrid retrieval; values still have to pass quote and plausibility checks
    # before they can become chart inputs.
    series = financial_series_tool(title, years)
    found_years = {entry.get("year") for entry in series}
    missing = [year for year in years if year not in found_years]
    chart_series = {
        "labels": [str(entry["year"]) for entry in series],
        "values": [entry["value"] for entry in series],
        "title": title,
        "ylabel": title,
    }
    tool = {
        "name": "financial_series_tool",
        "args": {"metric_description": question, "years": years},
    }

    # Never produce a partial chart while pretending the requested period is
    # complete. The user gets the available cited values and the missing years.
    if missing:
        return {
            "answer": _series_answer(series, title, missing=missing),
            "tool": tool,
            "series": chart_series,
            "sources": _sources(series),
            "chart_choice_needed": False,
        }

    chart_type = details.get("chart_type")
    colors = details.get("colors") or []
    needs_per_value_colors = chart_type in {"bar", "bar_horizontal", "pie"}
    colors_complete = bool(colors) and (
        len(colors) == 1 or len(colors) >= len(series)
        or not needs_per_value_colors
    )
    if not chart_type or not colors_complete:
        return {
            "answer": _series_answer(series, title),
            "tool": tool,
            "series": chart_series,
            "sources": _sources(series),
            "chart_choice_needed": True,
        }

    chart = chart_tool(
        chart_type=chart_type,
        labels=chart_series["labels"],
        values=chart_series["values"],
        title=title,
        ylabel=title,
        color=details.get("color"),
        colors=colors if len(colors) > 1 else None,
    )
    if chart.get("error"):
        return {
            "answer": f"Impossible de générer le graphique : {chart['error']}",
            "tool": tool,
            "series": chart_series,
            "sources": _sources(series),
            "chart_choice_needed": False,
        }
    return {
        "answer": f"Voici le graphique de {title} :\n\n![Graphique]({chart['path']})",
        "tool": {"name": "chart_tool", "args": {**details, **chart_series}},
        "series": chart_series,
        "sources": _sources(series),
        "chart_choice_needed": False,
    }
