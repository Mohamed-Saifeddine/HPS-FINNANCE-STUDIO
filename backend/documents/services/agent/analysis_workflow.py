"""Generic capability planner for financial analysis requests.

This is intentionally a planner/executor pair, not one workflow per wording:
the same capabilities can be composed for any question containing a series,
valuation, market snapshot, calculation, or visualization request.
"""

import re
from concurrent.futures import ThreadPoolExecutor

from documents.services.agent.quantitative_workflow import (
    VALUATION_KEYWORDS,
    _history_series,
    parse_chart_request,
    resolve_years,
    run_chart_workflow,
)
from documents.services.agent.tools import (
    chart_tool,
    financial_series_tool,
    market_data_tool,
    _canonical_metric,
)


MARKET_KEYWORDS = re.compile(
    r"\bcours\b|\bactions?\b|capitalisation|market\s*cap|\bp\s*/?\s*e\b|"
    r"\bper\b|\beps\b|dividende|\bbeta\b|"
    r"52\s*semaines|boursier|boursière",
    re.IGNORECASE,
)

MARKET_METRICS = (
    ("price", re.compile(r"cours|prix|action", re.IGNORECASE), "Cours (MAD)"),
    ("market_cap", re.compile(r"capitalisation|market\s*cap", re.IGNORECASE), "Capitalisation (MAD)"),
    ("pe_ratio", re.compile(r"\b(per|p/?e)\b", re.IGNORECASE), "PER"),
    ("eps", re.compile(r"\beps\b|bénéfice par action", re.IGNORECASE), "EPS"),
    ("dividend_yield_pct", re.compile(r"dividende|rendement", re.IGNORECASE), "Rendement du dividende (%)"),
    ("beta", re.compile(r"\bbeta\b", re.IGNORECASE), "Beta"),
)

QUALITATIVE_KEYWORDS = re.compile(
    r"stratégi\w*|risqu\w*|\brse\b|\besg\b|gouvernance|environnement|"
    r"durabilit\w*|cybersécurité|commentaire de gestion|politique|facteurs?|"
    r"power\s*card|innovation|recherche\s*(?:et|&)\s*d[ée]veloppement|\br\s*&\s*d\b|"
    r"\bsaas\b|revenu\w*\s+r[ée]current",
    re.IGNORECASE,
)
SERIES_KEYWORDS = re.compile(
    r"évolution|evolution|compar\w*|croissance|cagr|variation|entre|between|"
    r"de\s+20\d{2}|from\s+20\d{2}|last\s+\d+|latest\s+\d+|"
    r"\d+\s+derni\w*|\d+\s+last|\d+\s+latest",
    re.IGNORECASE,
)
TEXT_ONLY_ANALYSIS = re.compile(
    r"synth[èe]se\s+textuelle|sans\s+(?:répéter\s+le\s+)?tableau|"
    r"qu['’]?en\s+penses?|tu\s+penses\s+quoi|quel\s+est\s+ton\s+avis",
    re.IGNORECASE,
)

METRIC_PATTERNS = (
    ("revenue", re.compile(r"chiffres?\s+d\s*['’]?\s*affair\w*|\bca\b|revenu[s]?|revenue|turnover|sales", re.I)),
    ("net_income", re.compile(r"résultat\s+net|resultat\s+net|bénéfice\s+net|net\s+income|net\s+profit", re.I)),
    ("net_margin", re.compile(r"marge\s+(?:nette|bénéficiaire\s+nette)|net\s+margin", re.I)),
    ("ebitda_margin", re.compile(r"marge\s+(?:d['’]?ebitda|ebitda)|ebitda\s+margin", re.I)),
    ("operating_margin", re.compile(r"marge\s+(?:d['’]?exploitation|opérationnelle)|operating\s+margin", re.I)),
    ("ebitda", re.compile(r"\bebitda\b", re.I)),
    ("ebit", re.compile(r"résultat\s+(?:d['’]?exploitation|opérationnel)|operating\s+(?:income|profit)|\bebit\b", re.I)),
    ("assets", re.compile(r"total\s+(?:des\s+)?actifs?|\bassets?\b", re.I)),
    ("liabilities", re.compile(r"total\s+(?:des\s+)?dettes?|\bdettes?\b|\bpassif\b|\bliabilities\b", re.I)),
    ("equity", re.compile(r"capitaux\s+propres|fonds\s+propres|\bequity\b", re.I)),
    ("cash_flow", re.compile(r"flux\s+de\s+trésorerie|cash[-\s]*flow|cashflow", re.I)),
    ("cash", re.compile(r"trésorerie(?:\s+disponible)?|disponibilités|\bcash\b", re.I)),
    ("working_capital", re.compile(r"fonds\s+de\s+roulement|working\s+capital", re.I)),
    ("net_debt", re.compile(r"dette\s+(?:financière\s+)?nette|net\s+debt", re.I)),
    ("roe", re.compile(r"\broe\b|return\s+on\s+equity|rentabilité\s+(?:des\s+capitaux\s+propres|financière)", re.I)),
    ("roa", re.compile(r"\broa\b|return\s+on\s+assets|rentabilité\s+(?:des\s+)?actifs", re.I)),
)

METRIC_DESCRIPTIONS = {
    "revenue": "chiffre d'affaires consolidé",
    "net_income": "résultat net consolidé",
    "ebitda": "EBITDA consolidé",
    "ebit": "résultat d'exploitation consolidé",
    "assets": "total des actifs consolidés",
    "liabilities": "dettes financières consolidées",
    "equity": "capitaux propres consolidés",
    "cash_flow": "flux de trésorerie consolidé",
    "cash": "trésorerie disponible consolidée",
    "working_capital": "fonds de roulement consolidé",
    "net_debt": "dette financière nette consolidée",
    "roe": "ROE consolidé",
    "roa": "ROA consolidé",
    # This wording is the one used in HPS narrative passages ("rentabilité
    # opérationnelle"). It retrieves the annual source more reliably than the
    # accounting-table-only synonym "marge d'exploitation consolidée".
    "operating_margin": "marge opérationnelle",
    "net_margin": "marge nette consolidée",
    "ebitda_margin": "marge EBITDA consolidée",
}

METRIC_LABELS = {
    "revenue": "Chiffre d'affaires (MAD)",
    "net_income": "Résultat net (MAD)",
    "ebitda": "EBITDA (MAD)",
    "ebit": "Résultat d'exploitation (MAD)",
    "assets": "Total actif (MAD)",
    "liabilities": "Dettes financières (MAD)",
    "equity": "Capitaux propres (MAD)",
    "cash_flow": "Flux de trésorerie (MAD)",
    "cash": "Trésorerie (MAD)",
    "working_capital": "Fonds de roulement (MAD)",
    "net_debt": "Dette nette (MAD)",
    "roe": "ROE (%)",
    "roa": "ROA (%)",
    "operating_margin": "Marge d'exploitation (%)",
    "net_margin": "Marge nette (%)",
    "ebitda_margin": "Marge EBITDA (%)",
}


def _extract_metrics(question):
    """Extract every requested metric, preserving the user's order."""
    found = [key for key, pattern in METRIC_PATTERNS if pattern.search(question or "")]
    if not found:
        fallback = _canonical_metric(question)
        return [fallback] if fallback else []
    # Specific balance/cash-flow concepts contain the broad words used by the
    # generic patterns. Keep only the specific canonical metric in those cases.
    if "net_debt" in found:
        found = [key for key in found if key != "liabilities"]
    if "cash_flow" in found:
        found = [key for key in found if key != "cash"]
    return list(dict.fromkeys(found))


def build_analysis_plan(question, history=None, allow_mixed=False):
    """Create a capability plan from a natural-language question."""
    chart = parse_chart_request(question)
    # EV/EBITDA is a valuation metric. Remove that compound token before the
    # generic KPI resolver sees the substring "EBITDA" and creates a false
    # financial-series branch.
    metric_text = re.sub(r"ev\s*/?\s*ebitda", "", question, flags=re.IGNORECASE)
    metrics = _extract_metrics(metric_text)
    capabilities = []

    if metrics:
        capabilities.append("financial_series")
    if VALUATION_KEYWORDS.search(question):
        if re.search(r"ev\s*/?\s*ebitda", question, re.IGNORECASE):
            metrics.append("ev_ebitda")
        if re.search(r"altman|score\s+z|z-score", question, re.IGNORECASE):
            metrics.append("altman_z")
        capabilities.append("valuation")

    market_metrics = [key for key, pattern, _label in MARKET_METRICS if pattern.search(question)]
    if MARKET_KEYWORDS.search(question) and market_metrics:
        metrics.extend(market_metrics)
        capabilities.append("market_snapshot")

    # A mixed numeric/qualitative question must remain with the mixed router;
    # otherwise a deterministic numeric preflight would silently drop the
    # strategy/risk part of the user's request.
    if metrics and QUALITATIVE_KEYWORDS.search(question or "") and not chart and not allow_mixed:
        return None

    if chart:
        capabilities.append("chart")
    if chart and not metrics and not market_metrics and not VALUATION_KEYWORDS.search(question) and history:
        capabilities.append("chart_from_history")

    capabilities = list(dict.fromkeys(capabilities))
    if not capabilities:
        return None
    steps = []
    if "financial_series" in capabilities:
        steps.extend(["read_validated_series", "validate_requested_period"])
    if "valuation" in capabilities:
        steps.append("valuation_tool")
    if "market_snapshot" in capabilities:
        steps.append("market_data_tool")
    if "chart" in capabilities:
        steps.append("chart_tool_after_user_choices")
    period = resolve_years(question, metrics[0]) if metrics else None
    if metrics and not period and SERIES_KEYWORDS.search(question or ""):
        # An evolution request without bounds still needs a deterministic,
        # explicit window. Use the five latest validated years and expose the
        # chosen period in the workflow metadata instead of asking an LLM to
        # improvise it.
        period = resolve_years("last 5 years", metrics[0])
    return {
        "capabilities": capabilities,
        "metrics": list(dict.fromkeys(metrics)),
        "period": period,
        "chart": chart,
        "steps": steps,
        "question_type": (
            "valuation" if "valuation" in capabilities else
            "market" if "market_snapshot" in capabilities else
            "financial_series" if "financial_series" in capabilities else
            "chart_followup" if "chart_from_history" in capabilities else
            "unknown"
        ),
    }


def _market_chart(question, plan, history):
    """Execute the market capability when a visualization is requested."""
    chart = plan.get("chart") or {}
    if not MARKET_KEYWORDS.search(question):
        previous = _history_series(history)
        if not previous or not chart.get("chart_type") or not chart.get("colors"):
            return None
        data = previous
        tool = {"name": "chart_tool", "args": {}}
    else:
        snapshot = market_data_tool()
        if snapshot.get("error"):
            return {"answer": snapshot["error"], "tool": {"name": "market_data_tool", "args": {}}}
        values = {
            "price": snapshot.get("price"),
            "market_cap": snapshot.get("market_cap"),
            "pe_ratio": snapshot.get("pe_ratio_computed") or snapshot.get("pe_ratio_source"),
            "eps": snapshot.get("eps"),
            "dividend_yield_pct": snapshot.get("dividend_yield_pct"),
            "beta": snapshot.get("beta"),
        }
        labels = {key: label for key, _pattern, label in MARKET_METRICS}
        entries = [
            (labels[key], values[key])
            for key in plan["metrics"]
            if key in values and values[key] is not None
        ]
        if not entries:
            return {"answer": "Aucune donnée boursière disponible pour cette demande."}
        data = {
            "labels": [label for label, _value in entries],
            "values": [float(value) for _label, value in entries],
            "title": "Indicateurs boursiers de HPS",
            "ylabel": "Valeur",
        }
        tool = {"name": "market_data_tool", "args": {}}

    if not chart.get("chart_type") or not chart.get("colors"):
        rows = ["**Données boursières disponibles :**", "", "| Indicateur | Valeur |", "|---|---:|"]
        rows.extend(f"| {label} | {value:.2f} |" for label, value in zip(data["labels"], data["values"]))
        rows.append("\nChoisissez le type de graphique et une couleur pour chaque indicateur.")
        return {
            "answer": "\n".join(rows), "tool": tool, "series": data,
            "sources": [], "chart_choice_needed": True,
        }

    rendered = chart_tool(
        chart_type=chart["chart_type"], labels=data["labels"], values=data["values"],
        title=data["title"], ylabel=data["ylabel"], color=chart.get("color"),
        colors=chart.get("colors") if len(chart.get("colors", [])) > 1 else None,
    )
    if rendered.get("error"):
        return {"answer": rendered["error"], "tool": tool, "series": data, "sources": []}
    return {
        "answer": f"Voici le graphique de {data['title']} :\n\n![Graphique]({rendered['path']})",
        "tool": {"name": "chart_tool", "args": {**chart, **data}},
        "series": data, "sources": [], "chart_choice_needed": False,
    }


def run_analysis_workflow(question, history=None, allow_mixed=False):
    """Plan and execute a supported deterministic analysis request."""
    plan = build_analysis_plan(question, history, allow_mixed=allow_mixed)
    if not plan:
        return None

    if "chart" not in plan["capabilities"]:
        if "financial_series" not in plan["capabilities"]:
            return None
        if len(plan["metrics"]) > 1 or SERIES_KEYWORDS.search(question or ""):
            return _run_series_analysis(question, plan)
        return None

    # A chart-choice follow-up without a previous dataset should be answered
    # locally; sending it to the LLM only creates a slow, context-free answer.
    if (
        not plan.get("metrics")
        and "valuation" not in plan["capabilities"]
        and "market_snapshot" not in plan["capabilities"]
        and not _history_series(history)
    ):
        return {
            "answer": "Précisez le type de graphique et la couleur souhaitée après avoir choisi une série de données.",
            "tool": {"name": "chart_tool", "args": {}},
            "tools": [], "sources": [], "chart_choice_needed": True,
            "series": {"labels": [], "values": []}, "workflow": plan,
        }

    if (
        "market_snapshot" in plan["capabilities"]
        and "financial_series" not in plan["capabilities"]
        and "valuation" not in plan["capabilities"]
    ):
        result = _market_chart(question, plan, history)
    else:
        result = run_chart_workflow(question, history)
    if result:
        result["workflow"] = plan
    return result


def _format_value(metric_key, value):
    if metric_key in {"roe", "roa", "operating_margin", "net_margin", "ebitda_margin"}:
        return f"{float(value):.2f}".replace(".", ",") + " %"
    return f"{float(value) / 1_000_000:,.1f}".replace(",", " ").replace(".", ",") + " M MAD"


def _series_sources(series):
    sources = []
    for entry in series:
        if entry.get("document_id") is None or entry.get("page") is None:
            continue
        sources.append({
            "document_id": entry.get("document_id"),
            "page": entry.get("page"),
            "year": entry.get("year"),
            "source": entry.get("source"),
            "quote": entry.get("quote", ""),
            "section": entry.get("section"),
            "verified": bool(entry.get("verified")),
            "evidence_status": entry.get("evidence_status") or (
                "verified" if entry.get("verified") else "candidate"
            ),
            "used_in_answer": entry.get("used_in_answer", bool(entry.get("verified"))),
        })
    return sources


def _format_signed(number, suffix=" %"):
    return f"{number:+.2f}".replace(".", ",") + suffix


def _series_interpretation(metric_key, series):
    """Describe observed movements without attributing unsupported causes."""
    if len(series) < 2:
        return "La série ne contient pas assez de points pour dégager une tendance."

    first, last = series[0], series[-1]
    label = METRIC_LABELS.get(metric_key, metric_key).replace(" (MAD)", "").replace(" (%)", "")
    transitions = []
    for previous, current in zip(series, series[1:]):
        delta = float(current["value"]) - float(previous["value"])
        rate = (
            delta / abs(float(previous["value"])) * 100
            if float(previous["value"]) != 0
            else None
        )
        transitions.append({
            "year": current["year"],
            "delta": delta,
            "rate": rate,
        })

    total_delta = float(last["value"]) - float(first["value"])
    total_rate = (
        total_delta / abs(float(first["value"])) * 100
        if float(first["value"]) != 0
        else None
    )
    positive = sum(item["delta"] > 0 for item in transitions)
    negative = sum(item["delta"] < 0 for item in transitions)

    if positive == len(transitions):
        trajectory = "La progression est continue : aucun recul annuel n'apparaît dans la série."
    elif negative == len(transitions):
        trajectory = "Le recul est continu : aucune reprise annuelle n'apparaît dans la série."
    else:
        trajectory = (
            f"La trajectoire est irrégulière, avec {positive} hausse(s) et "
            f"{negative} baisse(s) annuelles."
        )

    if metric_key in {"roe", "roa", "operating_margin", "net_margin", "ebitda_margin"}:
        movement = _format_signed(total_delta, " point(s)")
        transition_value = lambda item: _format_signed(item["delta"], " point(s)")
    else:
        movement = _format_signed(total_rate) if total_rate is not None else _format_value(metric_key, total_delta)
        transition_value = lambda item: (
            _format_signed(item["rate"])
            if item["rate"] is not None
            else _format_value(metric_key, item["delta"])
        )

    strongest = max(transitions, key=lambda item: item["delta"])
    weakest = min(transitions, key=lambda item: item["delta"])
    details = [
        f"Entre {first['year']} et {last['year']}, le {label.lower()} passe de "
        f"**{_format_value(metric_key, first['value'])}** à "
        f"**{_format_value(metric_key, last['value'])}**, soit une évolution de "
        f"**{movement}**.",
        trajectory,
    ]
    if strongest["year"] == weakest["year"]:
        details.append(
            f"L'unique variation annuelle observée intervient en {strongest['year']} "
            f"({transition_value(strongest)})."
        )
    else:
        details.append(
            f"La variation la plus positive intervient en {strongest['year']} "
            f"({transition_value(strongest)}), tandis que la moins favorable intervient "
            f"en {weakest['year']} ({transition_value(weakest)})."
        )
    if len(transitions) >= 2:
        previous, latest = transitions[-2], transitions[-1]
        if latest["delta"] > previous["delta"]:
            details.append(f"Le mouvement s'accélère en {latest['year']} par rapport à l'année précédente.")
        elif latest["delta"] < previous["delta"]:
            details.append(f"Le mouvement ralentit en {latest['year']} par rapport à l'année précédente.")
    details.append(
        "Cette lecture décrit les données publiées ; elle ne permet pas, à elle seule, "
        "d'attribuer ces variations à une cause précise."
    )
    return " ".join(details)


def _run_series_analysis(question, plan):
    """Retrieve requested series concurrently and calculate only complete ranges."""
    years = plan.get("period")
    metrics = plan.get("metrics") or []
    if not years or not metrics:
        return None

    def fetch(metric_key):
        # DB-first with a focused hybrid-retrieval fallback for each missing
        # year. Independent metrics are still fetched concurrently below.
        return metric_key, financial_series_tool(METRIC_DESCRIPTIONS[metric_key], years)

    # Retrieval is independent per metric. Parallel execution makes a two-metric
    # comparison one retrieval round instead of two sequential agent/tool loops.
    with ThreadPoolExecutor(max_workers=min(4, len(metrics))) as pool:
        fetched = dict(pool.map(fetch, metrics))

    text_only = bool(TEXT_ONLY_ANALYSIS.search(question or ""))
    lines = ["**Analyse financière vérifiée :**", ""]
    sources = []
    complete = True
    for metric_key in metrics:
        series = sorted(fetched.get(metric_key, []), key=lambda entry: entry.get("year", 0))
        found = {entry.get("year") for entry in series}
        missing = [year for year in years if year not in found]
        label = METRIC_LABELS.get(metric_key, metric_key)
        lines.extend([f"**{label}**", ""])
        if not text_only:
            lines.extend([f"| Année | Valeur | Source |", "|---:|---:|---|"])
            for entry in series:
                source = entry.get("source") or "Rapport HPS"
                if entry.get("page"):
                    source += f", page {entry['page']}"
                lines.append(f"| {entry['year']} | {_format_value(metric_key, entry['value'])} | **{source}** |")
        if missing:
            complete = False
            lines.append(f"| - | Donnée manquante : {', '.join(map(str, missing))} | - |")
        elif len(series) >= 2:
            first, last = series[0], series[-1]
            change = (last["value"] - first["value"]) / abs(first["value"]) * 100 if first["value"] else None
            periods = last["year"] - first["year"]
            cagr = None
            if first["value"] > 0 and last["value"] > 0 and periods > 0:
                cagr = ((last["value"] / first["value"]) ** (1 / periods) - 1) * 100
            if change is not None:
                growth = f"{change:+.2f}".replace(".", ",")
                line = f"Variation totale : **{growth} %**"
                if cagr is not None:
                    line += f" ; CAGR : **{cagr:+.2f} %**".replace(".", ",")
                if not text_only:
                    lines.extend(["", line])
            lines.extend(["", _series_interpretation(metric_key, series)])
        sources.extend(_series_sources(series))
        lines.append("")

    if not complete:
        lines.extend([
            "**Attention :** la période demandée est incomplète. Les années manquantes sont affichées ci-dessus ; aucune variation ou aucun CAGR global n'est calculé à partir d'une série incomplète."
        ])
    else:
        lines.append("Les valeurs sont récupérées depuis les lignes financières validées et conservées avec leurs pages sources.")

    tools = [
        {"name": "financial_series_tool", "args": {"metric_description": METRIC_DESCRIPTIONS[key], "years": years}}
        for key in metrics
    ]
    return {
        "answer": "\n".join(lines),
        "tool": tools[0],
        "tools": tools,
        "sources": list({(s["document_id"], s["page"], s.get("quote", "")): s for s in sources}.values()),
        "chart_choice_needed": False,
        "workflow": plan,
    }
