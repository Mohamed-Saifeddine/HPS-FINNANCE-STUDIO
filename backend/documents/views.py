"""JSON API for the agents, consumed by the React frontend (frontend/).

`ask_api` runs the chosen agent on a question and returns its answer plus the tools
it used. `document_preview` renders a specific PDF page as an image so the frontend
can show exactly where an answer's figures/quotes came from. The UI itself lives in
the React app; Django only exposes these endpoints. Meant for local use
(`python manage.py runserver`), not production.
"""

import hashlib
import io
import json
import re
import threading
import time
from pathlib import Path

from django.conf import settings
from django.db.models import Count
from django.http import HttpResponse, JsonResponse
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt

from documents.models import AgentInteraction, Conversation, Document, FinancialMetric, MarketData, ToolCall
from documents.services.agent.analysis_workflow import run_analysis_workflow
from documents.services.agent.agents.supervisor import _CHART_KEYWORDS
from documents.services.agent.tools import (
    _canonical_metric,
    chart_tool as render_chart_tool,
    financial_series_tool,
    kpi_lookup,
    market_data_tool,
)

# Django's dev server is threaded by default, and pypdfium2 (a thin wrapper
# over the PDFium C library) isn't safe under concurrent access from multiple
# threads — two near-simultaneous preview requests (React StrictMode's double
# effect invoke reproduces it reliably) can crash with "PDFium: Data format
# error" on a perfectly valid file. Serializing all PDFium calls behind one
# lock trades a little throughput for correctness; fine for a local tool.
_pdfium_lock = threading.Lock()

CHARTS_DIR = Path(settings.BASE_DIR).parent / "data" / "charts"
_CHART_CHOICE_ANSWER_RE = re.compile(
    r"(quel(?:le)?\s+(?:type|couleur)|quelle\s+couleur|souhaites-tu|souhaitez-vous).{0,80}"
    r"(graphique|graphe|courbe|barres?|camembert|diagramme|couleur)",
    re.IGNORECASE | re.DOTALL,
)
_MARKDOWN_CHART_RE = re.compile(r"!\[[^\]]*]\(/api/chart-image/[^)]+\)")
_COLOR_WORDS_RE = re.compile(
    r"\b(rouge|bleu|vert|orange|violet|gris|noir|jaune|turquoise)\b",
    re.IGNORECASE,
)


def _chart_request_details(question):
    q = (question or "").lower()
    if not _CHART_KEYWORDS.search(q):
        return None
    if "horizont" in q:
        chart_type = "bar_horizontal"
    elif re.search(r"\b(courbe|ligne)\b", q):
        chart_type = "line"
    elif re.search(r"\b(camembert|pie)\b", q):
        chart_type = "pie"
    elif re.search(r"\baire\b", q):
        chart_type = "area"
    elif re.search(r"\bbarres?\b|\bhistogramme\b", q):
        chart_type = "bar"
    elif re.search(r"\b(graphe|graphique|diagramme|chart|visualis)", q):
        chart_type = "bar"
    else:
        chart_type = None
    colors = [match.group(1).lower() for match in _COLOR_WORDS_RE.finditer(q)]
    return {
        "chart_type": chart_type,
        "colors": colors,
        "color": colors[0] if colors else "rouge",
    }


def _parse_french_number(text):
    cleaned = re.sub(r"[^\d,.\-]", "", text or "")
    if not cleaned:
        return None
    # French display: "1 204,3" -> "1204.3". If both separators appear,
    # dots are thousands and comma is decimal for the report tables.
    if "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_series_from_history_table(input_messages):
    """Recover labels/values from the immediately previous assistant table.

    This is a guardrail for follow-ups like "transforme ce tableau en graphe".
    The LLM sometimes fabricates an image URL instead of calling chart_tool; if
    the previous answer already contains a simple markdown table, generating the
    chart deterministically is safer than asking the model to try again.
    """
    # An old table about debt or revenue must never become the source for a new
    # EBITDA chart follow-up.
    previous_assistant = next(
        (message for message in reversed(input_messages) if message.get("role") == "assistant"),
        None,
    )
    for message in ([previous_assistant] if previous_assistant else []):
        lines = [line.strip() for line in message.get("content", "").splitlines() if "|" in line]
        rows = []
        for line in lines:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) < 2 or all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                continue
            rows.append(cells)
        if len(rows) < 2:
            continue
        data_rows = rows[1:]
        labels, values = [], []
        for row in data_rows:
            value = _parse_french_number(row[1])
            if value is None:
                continue
            labels.append(re.sub(r"[*_`]", "", row[0]).strip())
            values.append(value)
        if labels and len(labels) == len(values):
            title = re.sub(r"[*_`]", "", rows[0][1] if len(rows[0]) > 1 else "Graphique").strip()
            return {"labels": labels, "values": values, "title": title, "ylabel": title}
    return None


def _recover_chart_from_history(question, input_messages):
    details = _chart_request_details(question)
    if not details:
        return None
    series = _extract_series_from_history_table(input_messages)
    if not series:
        return None
    chart = render_chart_tool(
        chart_type=details["chart_type"],
        labels=series["labels"],
        values=series["values"],
        title=series["title"],
        ylabel=series["ylabel"],
        color=details["color"],
        colors=details["colors"] or None,
    )
    if chart.get("error"):
        return None
    return {
        "answer": f"Voici le graphique généré à partir du tableau précédent :\n\n![Graphique]({chart['path']})",
        "tool": {"name": "chart_tool", "args": {**details, **series}},
        "series": series,
    }


_CHART_METRIC_LABELS = {
    "revenue": "Chiffre d'affaires (MAD)",
    "net_income": "Résultat net (MAD)",
    "ebitda": "EBITDA (MAD)",
    "ebit": "Résultat d'exploitation (MAD)",
    "assets": "Total actif (MAD)",
    "liabilities": "Dettes financières (MAD)",
    "equity": "Capitaux propres (MAD)",
    "net_debt": "Dette nette (MAD)",
}

_FAST_METRIC_LABELS = {
    "revenue": "chiffre d'affaires",
    "net_income": "résultat net",
    "ebitda": "EBITDA",
    "ebit": "résultat d'exploitation",
    "depreciation_amortization": "dotations aux amortissements",
    "assets": "total des actifs",
    "liabilities": "dettes financières",
    "equity": "capitaux propres",
    "cash_flow": "flux de trésorerie",
    "cash": "trésorerie disponible",
    "current_assets": "actif circulant",
    "current_liabilities": "passif circulant",
    "retained_earnings": "réserves / report à nouveau",
    "working_capital": "fonds de roulement",
    "net_debt": "dette financière nette",
    "roe": "ROE",
    "roa": "ROA",
    "operating_margin": "marge d'exploitation",
    "net_margin": "marge nette",
    "ebitda_margin": "marge EBITDA",
}

_PERCENT_METRICS = {"roe", "roa", "operating_margin", "net_margin", "ebitda_margin"}
_ANALYSIS_KEYWORDS = re.compile(
    r"\b(analyse|analyser|compare|comparer|comparaison|croissance|cagr|évolution|evolution|variation|vs)\b",
    re.I,
)
_MARKET_KEYWORDS = re.compile(
    r"\b(bourse|boursi[eè]re|cours|action|capitalisation|market cap|p/?e|per|eps|dividende|dividend|beta|52 semaines)\b",
    re.I,
)


def _chart_years(question, metric_key):
    """Resolve an explicit range or 'N latest years' without an LLM call."""
    q = (question or "").lower()
    range_match = re.search(
        r"(?:entre|de)\s*(20\d{2})\s*(?:et|a|à|[-–])\s*(20\d{2})",
        q,
    )
    if range_match:
        first, last = map(int, range_match.groups())
        if first <= last and last - first <= 30:
            return list(range(first, last + 1))
        return None

    count_match = re.search(
        r"\b(\d{1,2})\s+(?:derni\w+|ans?|ann\w+|exercices?)\b",
        q,
    )
    if count_match:
        count = int(count_match.group(1))
        if not 1 <= count <= 20:
            return None
        available = list(
            FinancialMetric.objects.filter(
                metric_name=metric_key,
                reliable=True,
                extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
            ).values_list("year", flat=True).distinct().order_by("-year")[:count]
        )
        return sorted(available)

    explicit_year = re.search(r"\b(20\d{2})\b", q)
    return [int(explicit_year.group(1))] if explicit_year else None


def _format_chart_value(value):
    millions = float(value) / 1_000_000
    formatted = f"{millions:,.1f}".replace(",", " ").replace(".", ",")
    return f"{formatted} M MAD"


def _format_metric_value(metric_key, value):
    if metric_key in _PERCENT_METRICS:
        return f"{float(value):.1f}".replace(".", ",") + " %"
    return _format_chart_value(value)


def _chart_analysis_from_args(question, args):
    labels = [str(label) for label in (args or {}).get("labels", [])]
    raw_values = (args or {}).get("values", [])
    if len(labels) < 2 or len(labels) != len(raw_values):
        return ""
    try:
        values = [float(value) for value in raw_values]
    except (TypeError, ValueError):
        return ""
    if not values or values[0] == 0:
        return ""

    metric_key = _canonical_metric(question) or _canonical_metric((args or {}).get("title", ""))
    label = _FAST_METRIC_LABELS.get(metric_key, "indicateur")
    first_label, last_label = labels[0], labels[-1]
    first_value, last_value = values[0], values[-1]
    absolute_change = last_value - first_value
    total_growth = absolute_change / abs(first_value) * 100

    year_labels = [int(label) for label in labels if re.fullmatch(r"20\d{2}", label)]
    periods = (year_labels[-1] - year_labels[0]) if len(year_labels) == len(labels) else len(values) - 1
    cagr = None
    if periods > 0 and first_value > 0 and last_value > 0:
        cagr = ((last_value / first_value) ** (1 / periods) - 1) * 100

    peak_index = max(range(len(values)), key=values.__getitem__)
    low_index = min(range(len(values)), key=values.__getitem__)
    direction = "progresse" if absolute_change > 0 else "recule" if absolute_change < 0 else "reste stable"
    growth_text = f"{total_growth:+.1f}".replace(".", ",")
    change_text = _format_metric_value(metric_key, absolute_change)
    cagr_text = f", avec un CAGR d'environ {cagr:.1f} %".replace(".", ",") if cagr is not None else ""

    return (
        f"\n\n**Analyse rapide :** le {label} {direction} entre {first_label} et {last_label}, "
        f"passant de {_format_metric_value(metric_key, first_value)} à "
        f"{_format_metric_value(metric_key, last_value)}. La variation totale est de "
        f"{growth_text} %, soit {change_text}{cagr_text}. "
        f"Le point haut de la période est {labels[peak_index]} "
        f"({_format_metric_value(metric_key, values[peak_index])}) et le point bas est "
        f"{labels[low_index]} ({_format_metric_value(metric_key, values[low_index])})."
    )


def _format_market_amount(value):
    if value is None:
        return "indisponible"
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}".replace(".", ",") + " Md MAD"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}".replace(".", ",") + " M MAD"
    return f"{value:,.2f}".replace(",", " ").replace(".", ",") + " MAD"


def _fast_market_preflight(question):
    # A market question that also asks for a chart belongs to the chart
    # workflow; otherwise this factual snapshot would swallow the visualization
    # request before market_data_tool + chart_tool can run.
    if _CHART_KEYWORDS.search(question) or not _MARKET_KEYWORDS.search(question):
        return None
    data = market_data_tool()
    if data.get("error"):
        return {"answer": data["error"], "tool": {"name": "market_data_tool", "args": {}}, "sources": []}

    price = f"{data['price']:.2f}".replace(".", ",")
    cap = _format_market_amount(data.get("market_cap"))
    pe = data.get("pe_ratio_computed") or data.get("pe_ratio_source")
    pe_text = f"{pe:.2f}".replace(".", ",") if pe is not None else "indisponible"
    dividend = data.get("dividend_yield_pct")
    dividend_text = f"{dividend:.2f} %".replace(".", ",") if dividend is not None else "indisponible"
    beta = data.get("beta")
    beta_text = f"{beta:.2f}".replace(".", ",") if beta is not None else "indisponible"
    low, high = data.get("week52_low"), data.get("week52_high")
    range_text = (
        f"{low:.0f}".replace(".", ",") + " - " + f"{high:.0f}".replace(".", ",") + " MAD"
        if low is not None and high is not None else "indisponible"
    )

    reading = []
    if pe is not None:
        reading.append(
            "Le PER est élevé, ce qui suggère une valorisation exigeante par rapport au résultat net."
            if pe >= 30 else
            "Le PER reste modéré par rapport au résultat net."
        )
    if dividend is not None:
        reading.append(
            "Le rendement du dividende est limité, donc le titre se lit davantage comme une valeur de croissance que comme une valeur de rendement."
            if dividend < 2 else
            "Le rendement du dividende apporte une composante de revenu intéressante."
        )
    if beta is not None and abs(beta) < 0.1:
        reading.append("Le beta très proche de zéro doit être interprété avec prudence, probablement à cause d'une faible liquidité du titre.")

    answer = (
        "**Analyse boursière rapide de HPS :**\n\n"
        f"| Indicateur | Valeur |\n"
        f"|---|---:|\n"
        f"| Cours | {price} {data.get('currency', 'MAD')} |\n"
        f"| Capitalisation boursière | {cap} |\n"
        f"| P/E / PER | {pe_text} |\n"
        f"| EPS | {str(data.get('eps')).replace('.', ',') if data.get('eps') is not None else 'indisponible'} |\n"
        f"| Rendement du dividende | {dividend_text} |\n"
        f"| Beta | {beta_text} |\n"
        f"| Fourchette 52 semaines | {range_text} |\n\n"
        + " ".join(reading)
        + f"\n\nSource : {data.get('source', 'source boursière')}, relevé du {data.get('scraped_at', '')}."
    )
    return {"answer": answer, "tool": {"name": "market_data_tool", "args": {}}, "sources": []}


def _sources_from_series(series):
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


def _chart_answer_from_series(series, metric_key):
    title = _CHART_METRIC_LABELS.get(metric_key, "Donnée financière (MAD)")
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
        lines.append(f"| {entry['year']} | {_format_chart_value(entry['value'])} | {source} |")
    lines.extend(("", "Choisissez le type de graphique et une couleur pour chaque année."))
    return "\n".join(lines)


def _fast_metric_preflight(question):
    """Answer simple one-year KPI questions from validated PostgreSQL rows.

    This deliberately skips comparisons and qualitative questions; those still
    go through the agent. The goal is to keep demo-critical factual questions
    usable even when the LLM server is slow or temporarily unavailable.
    """
    if _CHART_KEYWORDS.search(question) or _ANALYSIS_KEYWORDS.search(question):
        return None
    metric_key = _canonical_metric(question)
    years = _chart_years(question, metric_key) if metric_key else None
    if not metric_key or not years or len(years) != 1:
        return None

    # A one-year factual lookup must never launch live extraction when the
    # validated store has no row. Return an explicit absence immediately;
    # ingestion/extraction belongs to a separate pipeline, not the chat turn.
    series = kpi_lookup(metric_key, years)
    if not series:
        label = _FAST_METRIC_LABELS.get(metric_key, metric_key)
        return {
            "answer": f"Aucune donnée validée n'est disponible pour le {label} de HPS en {years[0]}.",
            "tool": {"name": "financial_series_tool", "args": {"metric_description": question, "years": years}},
            "sources": [],
        }
    entry = series[0]
    year = entry.get("year") or years[0]
    label = _FAST_METRIC_LABELS.get(metric_key, metric_key)
    value = _format_metric_value(metric_key, entry["value"])
    source = entry.get("source") or "Rapport HPS"
    if entry.get("page"):
        source += f", p. {entry['page']}"
    return {
        "answer": f"Le {label} de HPS en {year} était de **{value}**, selon le {source}.",
        "tool": {"name": "financial_series_tool", "args": {"metric_description": question, "years": years}},
        "sources": _sources_from_series(series),
    }


def _fast_chart_preflight(question, input_messages):
    """Run the generic capability planner before invoking an LLM."""
    return run_analysis_workflow(question, input_messages)


def chart_image(request, filename):
    """Serve a chart PNG generated by tools.py::chart_tool.

    os.path.basename-style validation (via Path.name) so a crafted filename
    can't escape CHARTS_DIR with '../' segments.
    """
    safe_name = Path(filename).name
    file_path = CHARTS_DIR / safe_name
    if not file_path.is_file():
        return JsonResponse({"error": "graphique introuvable"}, status=404)
    return HttpResponse(file_path.read_bytes(), content_type="image/png")

# Build each agent once and reuse across requests (they are stateless per question).
_AGENTS = {}


def _get_agent(kind):
    if kind not in _AGENTS:
        if kind == "financial":
            from documents.services.agent.agents.specialists import build_financial_agent
            _AGENTS[kind] = build_financial_agent()
        elif kind == "single":
            from documents.services.agent.agents.single import build_agent
            _AGENTS[kind] = build_agent()
        else:  # multi is the default: smart-routed, falls back to the full
               # supervisor only for mixed/ambiguous questions or chart requests
            from documents.services.agent.agents.supervisor import build_smart_router
            _AGENTS[kind] = build_smart_router()
    return _AGENTS[kind]


def _extract_sources(messages):
    """Pull citable sources out of every ToolMessage in the run.

    Tool return values are lists of dicts like {document_id, page, year, source,
    quote} (see tools.py) — LangChain serializes them to JSON in ToolMessage.content.
    compare_metric_tool nests them one level deeper (under "series"/"first"/"last"),
    so those are unpacked too. Deduplicated by (document_id, page, quote) since the
    same passage is often cited by more than one tool call.
    """
    sources, seen = [], set()
    for m in messages:
        if type(m).__name__ != "ToolMessage":
            continue
        try:
            data = json.loads(m.content)
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            candidates = [item] + item.get("series", [])
            candidates += [item[k] for k in ("first", "last") if isinstance(item.get(k), dict)]
            for c in candidates:
                doc_id, page = c.get("document_id"), c.get("page")
                if doc_id is None or page is None:
                    continue
                key = (doc_id, page, c.get("quote", ""))
                if key in seen:
                    continue
                seen.add(key)
                sources.append({
                    "document_id": doc_id, "page": page, "year": c.get("year"),
                    "source": c.get("source"), "quote": c.get("quote", ""),
                    "section": c.get("section"), "rank": c.get("rank"),
                    "verified": bool(c.get("verified")),
                })
    return sources


@csrf_exempt
def ask_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)
    try:
        data = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "invalid JSON"}, status=400)
    question = (data.get("question") or "").strip()
    kind = data.get("agent") or "multi"
    if not question:
        return JsonResponse({"error": "question vide"}, status=400)

    # First message of a new chat has no conversation_id yet; every later
    # message in the same browser session resends the one the first reply
    # returned. An unknown/stale id (e.g. from a since-cleared dev DB) falls
    # back to starting a fresh conversation instead of 404ing the whole ask.
    conversation = Conversation.objects.filter(pk=data.get("conversation_id")).first()
    if conversation is None:
        conversation = Conversation.objects.create(title=question[:255])

    # Conversation memory: the frontend resends prior {role, content} turns
    # (see App.jsx::buildHistory) on every call, since the agent graph itself
    # is stateless across separate invoke()s. Only user/assistant roles are
    # trusted here; anything else is dropped rather than passed to the LLM.
    raw_history = data.get("history") or []
    input_messages = [
        {"role": m.get("role"), "content": m.get("content")}
        for m in raw_history
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    workflow_history = []
    for m in raw_history:
        if m.get("role") not in ("user", "assistant") or not m.get("content"):
            continue
        item = {"role": m["role"], "content": m["content"]}
        if m["role"] == "assistant" and isinstance(m.get("sources"), list):
            item["sources"] = m["sources"]
        workflow_history.append(item)
    input_messages.append({"role": "user", "content": question})

    t0 = time.time()
    fast_metric = _fast_metric_preflight(question)
    if fast_metric:
        elapsed = round(time.time() - t0, 1)
        fast_tools = [fast_metric["tool"]]
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            final_answer=fast_metric["answer"], sources=fast_metric.get("sources", []),
            elapsed_seconds=elapsed,
        )
        for step, tool_call in enumerate(fast_tools, start=1):
            ToolCall.objects.create(
                interaction=interaction,
                tool_name=tool_call["name"],
                tool_input=tool_call.get("args") or {},
                step_order=step,
            )
        conversation.save()
        return JsonResponse({
            "answer": fast_metric["answer"],
            "tools": fast_tools,
            "sources": fast_metric.get("sources", []),
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "chart_choice_needed": False,
            "chart_series_count": 0,
            "chart_series_labels": [],
        })

    fast_market = _fast_market_preflight(question)
    if fast_market:
        elapsed = round(time.time() - t0, 1)
        fast_tools = [fast_market["tool"]]
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            final_answer=fast_market["answer"], sources=fast_market.get("sources", []),
            elapsed_seconds=elapsed,
        )
        for step, tool_call in enumerate(fast_tools, start=1):
            ToolCall.objects.create(
                interaction=interaction,
                tool_name=tool_call["name"],
                tool_input=tool_call.get("args") or {},
                step_order=step,
            )
        conversation.save()
        return JsonResponse({
            "answer": fast_market["answer"],
            "tools": fast_tools,
            "sources": fast_market.get("sources", []),
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "chart_choice_needed": False,
            "chart_series_count": 0,
            "chart_series_labels": [],
        })

    fast_chart = _fast_chart_preflight(question, workflow_history)
    if fast_chart:
        elapsed = round(time.time() - t0, 1)
        fast_tools = fast_chart.get("tools") or [fast_chart["tool"]]
        fast_chart_generated = fast_chart["tool"]["name"] == "chart_tool"
        fast_series = fast_chart.get("series") or {}
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            final_answer=fast_chart["answer"], sources=fast_chart.get("sources", []),
            elapsed_seconds=elapsed,
        )
        for step, tool_call in enumerate(fast_tools, start=1):
            ToolCall.objects.create(
                interaction=interaction,
                tool_name=tool_call["name"],
                tool_input=tool_call.get("args") or {},
                step_order=step,
            )
        conversation.save()
        return JsonResponse({
            "answer": fast_chart["answer"],
            "tools": fast_tools,
            "sources": fast_chart.get("sources", []),
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "chart_choice_needed": fast_chart.get("chart_choice_needed", not fast_chart_generated),
            "chart_series_count": len(fast_series.get("labels", [])),
            "chart_series_labels": fast_series.get("labels", []),
            "workflow": fast_chart.get("workflow"),
        })

    try:
        result = _get_agent(kind).invoke({"messages": input_messages})
    except Exception as exc:  # surface any agent error to the page instead of a 500
        return JsonResponse({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    messages = result["messages"]
    tools = [
        {"name": tc.get("name"), "args": tc.get("args")}
        for m in messages
        for tc in (getattr(m, "tool_calls", None) or [])
    ]
    final_answer = messages[-1].content
    chart_generated = any(t["name"] == "chart_tool" for t in tools)
    has_fake_chart_markdown = bool(_MARKDOWN_CHART_RE.search(final_answer or "")) and not chart_generated
    recovered_series = None
    if not chart_generated and (has_fake_chart_markdown or _CHART_KEYWORDS.search(question)):
        recovered = _recover_chart_from_history(question, input_messages)
        if recovered:
            final_answer = recovered["answer"]
            tools.append(recovered["tool"])
            chart_generated = True
            recovered_series = recovered.get("series")
    if chart_generated and _ANALYSIS_KEYWORDS.search(question):
        chart_args = next((t.get("args") or {} for t in tools if t.get("name") == "chart_tool"), None)
        analysis = _chart_analysis_from_args(question, chart_args)
        if analysis and "Analyse rapide" not in (final_answer or ""):
            final_answer = f"{final_answer}{analysis}"
    # Detected from the actual tool trace rather than asking the LLM to emit an
    # exact literal tag: tested live, the 9B model reliably ASKS for chart
    # type/color in prose (as instructed) but never reliably appends a fixed
    # marker string — a known small-model weakness for verbatim output. A
    # chart was requested and never actually generated this turn iff the
    # question names a chart and no chart_tool call is in the trace.
    chart_choice_needed = not chart_generated and (
        bool(_CHART_KEYWORDS.search(question)) or bool(_CHART_CHOICE_ANSWER_RE.search(final_answer))
    )
    if chart_choice_needed:
        recovered_series = recovered_series or _extract_series_from_history_table(
            input_messages + [{"role": "assistant", "content": final_answer}]
        )
    sources = _extract_sources(messages)
    sources.extend(result.get("sources", []))
    sources = list({
        (source.get("document_id"), source.get("page"), source.get("quote", "")): source
        for source in sources
    }.values())
    tools.extend(result.get("tools", []))
    elapsed = round(time.time() - t0, 1)

    # Journal this call the same way the ask/ask_multi CLI commands do (see
    # management/commands/ask.py, ask_multi.py) — until now only the CLI path
    # wrote AgentInteraction/ToolCall rows, so every question asked through the
    # actual chat UI left zero audit trail. This closes that gap.
    interaction = AgentInteraction.objects.create(
        conversation=conversation, question=question, model_name=kind,
        final_answer=final_answer, sources=sources, elapsed_seconds=elapsed,
    )
    for step, tc in enumerate(tools, start=1):
        ToolCall.objects.create(
            interaction=interaction,
            tool_name=tc["name"] or "",
            tool_input=tc["args"],
            step_order=step,
        )
    # Bump updated_at so the sidebar's conversation list sorts by recency.
    conversation.save()

    return JsonResponse({
        "answer": final_answer,
        "tools": tools,
        "sources": sources,
        "elapsed": elapsed,
        "conversation_id": conversation.id,
        "chart_choice_needed": chart_choice_needed,
        "chart_series_count": len((recovered_series or {}).get("labels", [])),
        "chart_series_labels": (recovered_series or {}).get("labels", []),
    })


def conversations_api(request):
    """List past conversations, most recently active first — the sidebar's
    ChatGPT-style history. GET /api/conversations
    """
    # Model.Meta.ordering alone isn't reliable here: annotate()'s implicit
    # GROUP BY (needed for Count over the reverse FK) can leave "most recently
    # updated first" undefined instead of just applying it — explicit beats
    # implicit for a JOIN+aggregate query like this one.
    conversations = Conversation.objects.annotate(message_count=Count("interactions")).order_by("-updated_at")
    return JsonResponse({
        "conversations": [
            {
                "id": c.id,
                "title": c.title or "Nouvelle conversation",
                "created_at": c.created_at.isoformat(),
                "updated_at": c.updated_at.isoformat(),
                "message_count": c.message_count,
            }
            for c in conversations if c.message_count > 0
        ],
    })


def conversation_detail_api(request, conversation_id):
    """Full turn-by-turn detail of one conversation, oldest first, in the
    exact shape the frontend's `turn` objects use — so reopening a past
    conversation is just "load these turns", no reconstruction logic needed.
    GET /api/conversations/<id>
    """
    conversation = Conversation.objects.filter(pk=conversation_id).first()
    if conversation is None:
        return JsonResponse({"error": "conversation introuvable"}, status=404)

    turns = []
    for interaction in conversation.interactions.order_by("created_at").prefetch_related("tool_calls"):
        turns.append({
            "id": interaction.id,
            "question": interaction.question,
            "answer": interaction.final_answer,
            "agent": interaction.model_name,
            "sources": interaction.sources or [],
            "tools": [{"name": tc.tool_name, "args": tc.tool_input} for tc in interaction.tool_calls.all()],
            "elapsed": interaction.elapsed_seconds,
            "at": interaction.created_at.isoformat(),
        })
    return JsonResponse({"id": conversation.id, "title": conversation.title, "turns": turns})


_TYPE_LABEL_FR = {
    "annual_report": "Rapport Annuel",
    "interim_report": "Rapport Semestriel",
    "esg_report": "Rapport ESG",
    "quarterly_release": "Communiqué Trimestriel",
    "earnings_presentation": "Présentation Résultats",
    "proxy_form": "Formulaire de vote",
}


def documents_api(request):
    """List real documents for the frontend's document panel, with how many
    chunks each has in Qdrant — a genuine "is this searchable yet" signal,
    not a fake placeholder. Same count pattern as ingest_v2.py::_already_ingested.
    """
    import pypdfium2 as pdfium
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    from documents.services.retrieval import HybridRetriever

    retriever = HybridRetriever()
    docs = Document.objects.all().order_by("-year", "title")

    results = []
    for d in docs:
        try:
            chunks = retriever.client.count(
                collection_name=retriever.collection,
                count_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=d.id))]),
            ).count
        except Exception:
            chunks = 0
        try:
            # Opening just reads the page tree (no rendering), so this stays
            # cheap even across the whole catalogue.
            with _pdfium_lock:
                page_count = len(pdfium.PdfDocument(d.file_path))
        except Exception:
            page_count = None
        results.append({
            "id": d.id,
            "title": d.title,
            "type_label": _TYPE_LABEL_FR.get(d.document_type, "Document"),
            "year": d.year,
            "language": d.language,
            "status": d.status,
            "chunks": chunks,
            "vectorized": chunks > 0,
            "page_count": page_count,
            "uploaded_at": d.ingested_at.isoformat() if d.ingested_at else None,
        })

    return JsonResponse({"documents": results, "total": len(results)})


_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB, matches the UI's stated limit


@csrf_exempt
def documents_upload(request):
    """Register a new PDF: save it to disk + create a Document(status=pending).

    Deliberately does NOT run ingestion (Docling parsing + embedding takes
    minutes, far too slow for a request/response cycle) — the new row shows up
    in the panel as "en attente" and a real ingest_v2 run picks it up, exactly
    like a scraped document would. Real file, real DB row; the only thing
    deferred is the slow step, and the UI says so.
    """
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)

    upload = request.FILES.get("file")
    if not upload:
        return JsonResponse({"error": "aucun fichier reçu"}, status=400)
    if not upload.name.lower().endswith(".pdf"):
        return JsonResponse({"error": "seuls les fichiers PDF sont acceptés"}, status=400)
    if upload.size > _MAX_UPLOAD_BYTES:
        return JsonResponse({"error": "fichier trop volumineux (max 50 Mo)"}, status=400)

    try:
        year = int(request.POST.get("year", ""))
    except ValueError:
        return JsonResponse({"error": "année requise (nombre entier)"}, status=400)
    document_type = request.POST.get("document_type") or Document.DocumentType.ANNUAL_REPORT
    language = request.POST.get("language") or Document.Language.FRENCH
    if document_type not in Document.DocumentType.values:
        return JsonResponse({"error": f"document_type invalide : {document_type}"}, status=400)
    if language not in Document.Language.values:
        return JsonResponse({"error": f"language invalide : {language}"}, status=400)

    content = upload.read()
    sha256 = hashlib.sha256(content).hexdigest()
    existing = Document.objects.filter(sha256=sha256).first()
    if existing:
        return JsonResponse({"error": f"document déjà présent (« {existing.title} »)"}, status=409)

    year_dir = Path(settings.BASE_DIR).parent / "data" / "raw_pdfs" / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{document_type}_{language}_{sha256[:8]}.pdf"
    file_path = year_dir / filename
    file_path.write_bytes(content)

    title = Path(upload.name).stem
    document = Document.objects.create(
        year=year, title=title, document_type=document_type, language=language,
        source_url="upload://manuel", file_path=str(file_path), sha256=sha256,
        status=Document.Status.PENDING,
    )
    return JsonResponse({
        "id": document.id, "title": document.title, "year": document.year,
        "type_label": _TYPE_LABEL_FR.get(document.document_type, "Document"),
        "language": document.language, "status": document.status,
        "chunks": 0, "vectorized": False, "page_count": None, "uploaded_at": None,
    }, status=201)


def document_file(request):
    """Stream the original PDF so 'ouvrir le PDF complet' opens it in the
    browser's native viewer. GET /api/document-file?document_id=..
    The frontend appends #page=N itself (the standard PDF-viewer URL fragment
    for "open at this page") — that's a client-side navigation detail, not
    something a Content-Disposition header can express.
    """
    document_id = request.GET.get("document_id")
    try:
        document = Document.objects.get(pk=document_id)
    except (Document.DoesNotExist, ValueError):
        return JsonResponse({"error": "document introuvable"}, status=404)

    try:
        content = Path(document.file_path).read_bytes()
    except OSError as exc:
        return JsonResponse({"error": f"fichier illisible : {exc}"}, status=500)

    response = HttpResponse(content, content_type="application/pdf")
    response["Content-Disposition"] = f'inline; filename="{document.title}.pdf"'
    return response


def document_preview(request):
    """Render one PDF page as a PNG, so the frontend can show exactly where an
    answer's figure/quote came from. GET /api/document-preview?document_id=..&page=..
    """
    document_id = request.GET.get("document_id")
    page_param = request.GET.get("page")
    if not document_id or not page_param:
        return JsonResponse({"error": "document_id et page requis"}, status=400)
    try:
        page = int(page_param)
        document = Document.objects.get(pk=document_id)
    except (Document.DoesNotExist, ValueError):
        return JsonResponse({"error": "document ou page invalide"}, status=404)

    import pypdfium2 as pdfium  # heavy import, deferred until actually needed

    try:
        with _pdfium_lock:
            pdf = pdfium.PdfDocument(document.file_path)
            total_pages = len(pdf)
            if not (1 <= page <= total_pages):
                return JsonResponse({"error": f"page hors limites (1-{total_pages})"}, status=400)
            # scale=2.0: sharp enough to read table figures on screen without a huge payload.
            image = pdf[page - 1].render(scale=2.0).to_pil()
    except Exception as exc:
        return JsonResponse({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    response = HttpResponse(buf.getvalue(), content_type="image/png")
    # Exposed so the frontend's next/prev pagination knows its bounds without
    # a second round-trip; browsers hide custom headers from JS unless listed here.
    response["X-Total-Pages"] = str(total_pages)
    response["Access-Control-Expose-Headers"] = "X-Total-Pages"
    return response


_DOC_TYPE_LABELS = {
    "annual_report": "Rapports annuels",
    "interim_report": "Rapports semestriels",
    "esg_report": "Rapports ESG",
    "quarterly_release": "Communiqués",
    "earnings_presentation": "Présentations",
}
_SOURCE_USAGE_LABELS = [
    ("annual_report", "Rapports annuels"),
    ("interim_report", "Rapports semestriels"),
    ("esg_report", "Rapports ESG"),
    ("quarterly_release", "Communiqués"),
    ("earnings_presentation", "Présentations"),
]


def dashboard_api(request):
    """Summary data for the Accueil page: real KPIs (base) + real market data
    (bourse), kept clearly separate — never a figure computed by mixing the two
    without saying so. GET /api/dashboard

    Every number here is either read straight from FinancialMetric (already
    validated by clean_kpis.py) or from the latest MarketData snapshot — none
    of it is invented for the sake of filling a dashboard card.
    """
    # --- Revenue series, last 5 years with a reliable figure --- #
    revenue_years = sorted({
        y for y in FinancialMetric.objects
        .filter(metric_name="revenue", reliable=True,
                extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED])
        .values_list("year", flat=True)
    })[-5:]
    revenue_rows = kpi_lookup("revenue", revenue_years)
    revenue_series = [{"year": r["year"], "value": r["value"]} for r in revenue_rows]

    # --- Latest-year KPIs with a YoY delta against the prior year --- #
    def _kpi_with_delta(metric):
        rows = {r["year"]: r["value"] for r in kpi_lookup(metric, list(range(2015, 2027)))}
        if not rows:
            return None
        latest_year = max(rows)
        prev_year = max((y for y in rows if y < latest_year), default=None)
        entry = {"year": latest_year, "value": rows[latest_year]}
        if prev_year is not None and rows[prev_year]:
            entry["prev_year"] = prev_year
            entry["yoy_pct"] = round((rows[latest_year] - rows[prev_year]) / abs(rows[prev_year]) * 100, 1)
        return entry

    kpis = {
        "revenue": _kpi_with_delta("revenue"),
        "net_income": _kpi_with_delta("net_income"),
        "net_margin": _kpi_with_delta("net_margin"),
    }

    # --- Market snapshot + a REAL day-over-day change, only if we actually
    # have two snapshots far enough apart — never a fabricated trend. --- #
    market = None
    latest_md = MarketData.objects.first()
    if latest_md:
        market = {
            "price": float(latest_md.price),
            "currency": latest_md.currency,
            "pe_ratio": float(latest_md.pe_ratio) if latest_md.pe_ratio is not None else None,
            "dividend_yield_pct": float(latest_md.dividend_yield_pct) if latest_md.dividend_yield_pct is not None else None,
            "week52_low": float(latest_md.week52_low) if latest_md.week52_low is not None else None,
            "week52_high": float(latest_md.week52_high) if latest_md.week52_high is not None else None,
            "scraped_at": latest_md.scraped_at.isoformat(),
            "change_pct": None,
            "history_points": MarketData.objects.count(),
        }
        day_old = MarketData.objects.filter(
            scraped_at__lte=latest_md.scraped_at - timezone.timedelta(hours=20)
        ).first()
        if day_old and float(day_old.price):
            market["change_pct"] = round((float(latest_md.price) - float(day_old.price)) / float(day_old.price) * 100, 2)

    # --- Document counts, grouped the same way the "sources" strip shows them --- #
    counts = dict(Document.objects.values_list("document_type").annotate(n=Count("id")))
    sources = {
        _DOC_TYPE_LABELS.get(k, k): v for k, v in counts.items() if k in _DOC_TYPE_LABELS
    }
    sources["Autres documents"] = sum(v for k, v in counts.items() if k not in _DOC_TYPE_LABELS)

    # --- Source usage in actual answers: count cited source pages stored by
    # ask_api::_extract_sources, grouped by the cited Document type. This makes
    # the donut an audit signal, not a fake business-segment split.
    source_usage_counts = {label: 0 for _, label in _SOURCE_USAGE_LABELS}
    source_usage_counts["Autres documents"] = 0
    cited_pairs = set()
    for interaction_sources in AgentInteraction.objects.exclude(sources__isnull=True).values_list("sources", flat=True):
        if not isinstance(interaction_sources, list):
            continue
        for source in interaction_sources:
            if not isinstance(source, dict):
                continue
            doc_id, page = source.get("document_id"), source.get("page")
            if doc_id is None or page is None:
                continue
            cited_pairs.add((doc_id, page))
    if cited_pairs:
        documents_by_id = {
            d.id: d.document_type
            for d in Document.objects.filter(id__in={doc_id for doc_id, _ in cited_pairs})
        }
        for doc_id, _page in cited_pairs:
            label = _DOC_TYPE_LABELS.get(documents_by_id.get(doc_id), "Autres documents")
            source_usage_counts[label] = source_usage_counts.get(label, 0) + 1
    answer_source_usage = [
        {"label": label, "value": count}
        for _key, label in _SOURCE_USAGE_LABELS
        if (count := source_usage_counts.get(label, 0)) > 0
    ]
    other_count = source_usage_counts.get("Autres documents", 0)
    if other_count:
        answer_source_usage.append({"label": "Autres documents", "value": other_count})

    # Chronological price series for the sparkline — only the REAL snapshots
    # we already have; capped at 30 so the payload stays small once the
    # launchd cron has built up months of history.
    price_history = list(reversed(list(
        MarketData.objects.order_by("-scraped_at").values_list("price", flat=True)[:30]
    )))
    price_history = [float(p) for p in price_history]

    return JsonResponse({
        "revenue_series": revenue_series,
        "kpis": kpis,
        "market": market,
        "price_history": price_history,
        "sources": sources,
        "answer_source_usage": answer_source_usage,
        "total_documents": Document.objects.count(),
        "total_chunks_note": None,  # not tracked in PostgreSQL; Qdrant-side count, omitted rather than guessed
    })
