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
import logging
import re
import threading
import time
from functools import wraps
from pathlib import Path

from django.conf import settings
from django.db.models import Count
from django.http import HttpResponse, JsonResponse
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt

from documents.models import AgentInteraction, Conversation, Document, FinancialMetric, MarketData, ToolCall
from documents.services.agent.analysis_workflow import run_analysis_workflow
from documents.services.agent.agents.supervisor import _CHART_KEYWORDS
from documents.services.agent.quantitative_workflow import (
    VALUATION_KEYWORDS,
    extract_latest_year_count,
)
from documents.services.agent.query_intelligence import analyze_query
from documents.services.agent.financial_report_generator import (
    generate_financial_report_from_brief,
    revise_financial_report_draft,
    should_generate_financial_report,
)
from documents.services.agent.report_comparison import (
    compare_report_vintages,
    parse_report_vintage_request,
    report_metrics_in_question,
)
from documents.services.agent.comparative_analysis import (
    build_report_vintage_pack,
    requested_comparison_type,
    should_use_comparative_workflow,
)
from documents.services.agent.query_normalizer import normalize_query
from documents.services.agent.narrative_consistency import should_compare_narratives
from documents.services.agent.management_claim_verification import (
    should_verify_management_claim,
)
from documents.services.agent.tools import (
    _canonical_metric,
    chart_tool as render_chart_tool,
    financial_series_tool,
    kpi_lookup,
    market_data_tool,
    valuation_tool,
)
from documents.services.report_pdf import (
    REPORTS_DIR,
    export_markdown_report,
    export_markdown_report_to_docx,
    export_markdown_report_to_pdf,
)

logger = logging.getLogger(__name__)


def _json_error_boundary(view):
    """Keep API failures machine-readable, including preflight exceptions."""
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        try:
            return view(request, *args, **kwargs)
        except Exception as exc:
            logger.exception("Unhandled error in %s", view.__name__)
            return JsonResponse({
                "error": f"Erreur interne ({type(exc).__name__}).",
            }, status=500)

    return wrapped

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
    r"\b(rouges?|bleus?|bleues?|verts?|vertes?|oranges?|violets?|violettes?|"
    r"gris|grise|grises|noirs?|noires?|jaunes?|turquoises?)\b",
    re.IGNORECASE,
)
_COLOR_CANONICAL = {
    "rouges": "rouge", "bleus": "bleu", "bleue": "bleu", "bleues": "bleu",
    "verts": "vert", "verte": "vert", "vertes": "vert", "oranges": "orange",
    "violets": "violet", "violette": "violet", "violettes": "violet", "grise": "gris",
    "grises": "gris", "noirs": "noir", "noire": "noir", "noires": "noir",
    "jaunes": "jaune", "turquoises": "turquoise",
}
_REPORT_COMPARISON_RE = re.compile(
    r"(?:[ée]cart|diff[ée]rence|compar\w*).{0,100}(?:rapport|document)|"
    r"(?:rapport|document).{0,100}(?:[ée]cart|diff[ée]rence|compar\w*)|"
    r"(?:v[ée]rifi\w*|m[êe]me|identiqu\w*|correspond\w*).{0,140}(?:rapport|document)|"
    r"(?:rapport|document).{0,140}(?:m[êe]me|identiqu\w*|correspond\w*)",
    re.IGNORECASE | re.DOTALL,
)
_REPORT_VINTAGE_VALUE_RE = re.compile(
    r"\b(?:dans|selon|repr(?:is|ise|end|endre|endre)|publi[ée]\w*|issu\w*)\b"
    r".{0,50}\b(?:rapport|document)\b|"
    r"\b(?:rapport|document)\b.{0,50}"
    r"\b(?:relati\w*|pour|sur|colonne|comparati\w*)\b",
    re.IGNORECASE | re.DOTALL,
)
_SHORT_FOLLOWUP_RE = re.compile(
    r"^(?:oui|non|ok|d'accord|exact(?:ement)?|vas?[- ]?y|alors|donc|"
    r"(?:19|20)\d{2})(?:[\s,;:/+\-]*(?:avec|et|vs|versus|pour|de|du|au|"
    r"(?:19|20)\d{2}))*[.!?\s]*$",
    re.IGNORECASE,
)
_CONTEXT_REFERENCE_RE = re.compile(
    r"\b(?:celui|celle|ceux|celles|ça|cela|cette\s+valeur|"
    r"(?:ces|ses)\s+(?:chiffres|valeurs|données|résultats)|"
    r"le\s+même|la\s+même|les\s+mêmes|même\s+chose|précédent\w*|"
    r"compare[- ]?(?:le|la|les)\s+(?:deux|m[êe]mes?|pr[ée]c[ée]dent\w*)|"
    r"explique[- ]?(?:le|la|les)\s+(?:deux|m[êe]mes?|pr[ée]c[ée]dent\w*)|"
    r"fais[- ]?(?:en|le|la|les)|transforme[- ]?(?:le|la|les)|"
    r"affiche-(?:le|la|les)|affiche\s+(?:ça|cela|ceci)|"
    r"ajoute[- ]?(?:le|la|les))\b",
    re.IGNORECASE,
)
_CONTEXT_INTERPRETATION_RE = re.compile(
    r"(?:qu['’]?en\s+penses?|penses?-?tu|tu\s+penses\s+quoi|avis|"
    r"interpr[èe]t\w*|comment\w*|analyse\w*|explique\w*)",
    re.IGNORECASE,
)
_CONTEXT_NUMERIC_REFERENCE_RE = re.compile(
    r"\b(?:ces|ses)\s+(?:chiffres|valeurs|données|résultats)\b",
    re.IGNORECASE,
)
_CONTEXT_OPINION_RE = re.compile(
    r"(?:qu['’]?en\s+penses?|penses?-?tu|tu\s+penses\s+quoi|quel\s+est\s+ton\s+avis)",
    re.IGNORECASE,
)
_CONTEXT_CONTINUATION_RE = re.compile(
    r"^(?:et\b|aussi\b|ensuite\b|maintenant\b|pourquoi\b|comment\b|"
    r"compare\b|fais\b|affiche\b|transforme\b|ajoute\b|en\s+(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)
_CONTEXT_SOCIAL_RE = re.compile(
    r"^(?:bonjour|salut|merci|ok|d'accord|au revoir|bonne journée)[.!?\s]*$",
    re.IGNORECASE,
)
_CONTEXT_DOCUMENT_ANCHOR_RE = re.compile(
    r"stratégi\w*|risqu\w*|\brse\b|\besg\b|gouvernance|international\w*|"
    r"cybersécurité|rapport\w*|document\w*",
    re.IGNORECASE,
)
_CONTEXT_MARKET_ANCHOR_RE = re.compile(
    r"bourse|boursi[eè]re|cours|action|capitalisation|\bper\b|p/?e|eps|dividende|beta",
    re.IGNORECASE,
)
_CONTEXT_METRIC_LABELS = {
    "revenue": "chiffre d'affaires",
    "net_income": "résultat net",
    "ebitda": "EBITDA",
    "ebit": "résultat d'exploitation",
    "assets": "total des actifs",
    "liabilities": "dettes financières",
    "equity": "capitaux propres",
    "cash_flow": "flux de trésorerie",
    "cash": "trésorerie disponible",
    "working_capital": "fonds de roulement",
    "net_debt": "dette nette",
    "roe": "ROE",
    "roa": "ROA",
    "operating_margin": "marge d'exploitation",
    "net_margin": "marge nette",
    "ebitda_margin": "marge EBITDA",
}
_MAX_SERVER_HISTORY_TURNS = 12
_MAX_HISTORY_ANSWER_CHARS = 2400
_REPORT_DRAFT_FOOTER = (
    "\n\n---\n"
    "**Brouillon du rapport généré.** "
    "Dis-moi les modifications à faire, ou réponds **valide et génère le PDF** "
    "pour produire le rapport final."
)
_REPORT_CONFIRMATION_RE = re.compile(
    r"\b(?:valide|valid[eé]|ok|oui|finalise|g[ée]n[èe]re|exporte|cr[ée]e|produis)\b"
    r".{0,100}\b(?:pdf|rapport|final)\b|"
    r"^\s*(?:oui|ok|valid[eé]?|valide)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_REPORT_REVISION_RE = re.compile(
    r"\b(?:modifie|corrige|ajoute|retire|enl[èe]ve|change|remplace|r[ée][ée]cris|"
    r"allonge|raccourcis|d[ée]taille|simplifie|inclu[st]?|ins[èe]re)\b",
    re.IGNORECASE,
)


def _chart_request_details(question):
    q = (question or "").lower()
    if not _CHART_KEYWORDS.search(q):
        return None
    if "horizont" in q:
        chart_type = "bar_horizontal"
    elif re.search(
        r"\bcourbes?\b|\bgraphiques?\s+en\s+lignes?\b|\blines?\s+charts?\b",
        q,
    ):
        chart_type = "line"
    elif re.search(r"\b(camembert|pie)\b", q):
        chart_type = "pie"
    elif re.search(r"\baire\b", q):
        chart_type = "area"
    elif re.search(r"\bbarres?\b|\bhistogramme\b", q):
        chart_type = "bar"
    else:
        chart_type = None
    colors = [
        _COLOR_CANONICAL.get(match.group(1).lower(), match.group(1).lower())
        for match in _COLOR_WORDS_RE.finditer(q)
    ]
    return {
        "chart_type": chart_type,
        "colors": colors,
        "color": colors[0] if colors else None,
    }


def _resolve_contextual_followup(question, history):
    """Rewrite a conversational follow-up as a standalone analytical request.

    The original text remains what the UI and audit log display. This enriched
    version is only used by deterministic planners and the agent router, whose
    keyword classification otherwise sees just the final phrase ("et en 2023 ?").
    """
    clean = " ".join((question or "").split())
    if not clean or not history or _CONTEXT_SOCIAL_RE.match(clean):
        return clean
    # A complete deliverable request is self-contained even when it contains
    # verbs such as "ajoute les graphiques". The generic follow-up detector
    # used to interpret that wording as a reference to the previous answer and
    # injected raw chat/table content into the report objective.
    if should_generate_financial_report(clean):
        return clean

    # "Affiche les preuves de l'affirmation suivante : ..." is a complete
    # claim-verification request. The leading verb "Affiche" must not turn it
    # into a follow-up and inject unrelated tables or chart wording from the
    # previous conversation.
    if re.search(
        r"\b(?:l['’])?(?:affirmation|d[ée]claration)\s+suivante\b",
        clean,
        re.IGNORECASE,
    ):
        return clean

    previous_assistant = next(
        (
            message.get("content", "")
            for message in reversed(history)
            if message.get("role") == "assistant" and message.get("content")
        ),
        "",
    )

    current_metric = _canonical_metric(clean)
    has_domain_anchor = bool(
        current_metric
        or _CONTEXT_DOCUMENT_ANCHOR_RE.search(clean)
        or _CONTEXT_MARKET_ANCHOR_RE.search(clean)
    )
    is_reference = bool(_CONTEXT_REFERENCE_RE.search(clean))
    is_continuation = bool(_CONTEXT_CONTINUATION_RE.search(clean))
    is_short_confirmation = len(clean) <= 100 and bool(_SHORT_FOLLOWUP_RE.match(clean))
    chart_without_metric = bool(_CHART_KEYWORDS.search(clean)) and not current_metric
    clarification_followup = bool(
        len(clean) <= 100
        and has_domain_anchor
        and re.search(
            r"besoin d'une pr[ée]cision|souhaitez-vous dire|lequel|laquelle|pr[ée]cisez",
            previous_assistant,
            re.IGNORECASE,
        )
    )
    contextual = (
        is_reference
        or bool(_CONTEXT_OPINION_RE.search(clean))
        or is_short_confirmation
        or chart_without_metric
        or clarification_followup
        or (is_continuation and (not has_domain_anchor or not re.search(r"\b(?:19|20)\d{2}\b", clean)))
        or (len(clean) <= 160 and not has_domain_anchor)
    )
    if not contextual:
        return clean

    recent = [
        message for message in history[-6:]
        if message.get("role") in {"user", "assistant"} and message.get("content")
    ]
    user_messages = [message["content"] for message in recent if message["role"] == "user"]
    all_messages = [message["content"] for message in recent]
    previous_metric = next(
        (
            _canonical_metric(content)
            for content in reversed(all_messages)
            if _canonical_metric(content)
        ),
        None,
    )
    inherited_metric = current_metric or previous_metric

    current_years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", clean)]
    history_years = []
    for content in all_messages:
        history_years.extend(int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", content))
    for message in recent:
        for source in message.get("sources") or []:
            try:
                source_year = int(source.get("year"))
            except (TypeError, ValueError):
                continue
            if 1900 <= source_year <= 2100:
                history_years.append(source_year)
    if current_years and re.search(r"compar|avec|versus|\bvs\b|les deux", clean, re.IGNORECASE):
        inherited_years = history_years + current_years
    elif current_years:
        inherited_years = current_years
    else:
        inherited_years = history_years
    inherited_years = list(dict.fromkeys(inherited_years))[-12:]

    if (
        inherited_metric
        and (
            _CONTEXT_NUMERIC_REFERENCE_RE.search(clean)
            or _CONTEXT_OPINION_RE.search(clean)
        )
        and _CONTEXT_INTERPRETATION_RE.search(clean)
    ):
        label = _CONTEXT_METRIC_LABELS.get(inherited_metric, inherited_metric)
        if inherited_years:
            low, high = min(inherited_years), max(inherited_years)
            period = f"en {low}" if low == high else f"entre {low} et {high}"
        else:
            period = "sur la période précédente"
        return (
            f"Analyse l'évolution de {label} {period}. "
            "Interprète les variations observées sans inventer de causalité. "
            "Réponds par une synthèse textuelle concise sans répéter le tableau."
        )

    if clarification_followup and inherited_metric:
        label = _CONTEXT_METRIC_LABELS.get(inherited_metric, inherited_metric)
        if inherited_years:
            low, high = min(inherited_years), max(inherited_years)
            period = f"en {low}" if low == high else f"entre {low} et {high}"
            return f"Donne {label} {period}."
        return f"Donne {label}."

    context_lines = ["Contexte conversationnel à conserver :"]
    if inherited_metric:
        context_lines.append(
            f"- Indicateur concerné : {_CONTEXT_METRIC_LABELS.get(inherited_metric, inherited_metric)}."
        )
    if inherited_years:
        low, high = min(inherited_years), max(inherited_years)
        period = str(low) if low == high else f"entre {low} et {high}"
        context_lines.append(f"- Période concernée : {period}.")
    for message in recent[-4:]:
        role = "Utilisateur" if message["role"] == "user" else "Assistant"
        limit = 500 if message["role"] == "user" else 1000
        excerpt = " ".join(message["content"].split())[:limit]
        context_lines.append(f"- {role} : {excerpt}")
    context_lines.extend(("", f"Nouvelle demande : {clean}"))
    return "\n".join(context_lines)


def _conversation_history(conversation, payload_history):
    """Return persistent server history, with browser history as new-chat fallback."""
    interactions = list(
        conversation.interactions.order_by("-created_at")[:_MAX_SERVER_HISTORY_TURNS]
    )
    if interactions:
        history = []
        for interaction in reversed(interactions):
            history.extend([
                {"role": "user", "content": interaction.question},
                {
                    "role": "assistant",
                    "content": interaction.final_answer[:_MAX_HISTORY_ANSWER_CHARS],
                    "sources": interaction.sources or [],
                },
            ])
        return history
    return [
        message for message in (payload_history or [])
        if message.get("role") in {"user", "assistant"} and message.get("content")
    ][-_MAX_SERVER_HISTORY_TURNS * 2:]


def _is_report_vintage_request(question):
    """Detect an exercise value requested across distinct report vintages."""
    clean = question or ""
    # Narrative comparisons belong to the StateGraph narrative engine. They
    # may mention several reports, but they do not ask to compare the same
    # numeric exercise value across two publication vintages.
    if should_compare_narratives(clean):
        return False
    # Budget/Forecast comparisons may mention several exercises and reports,
    # but they compare scenarios, not two publication vintages. Keep that
    # higher-level intent on the comparative workflow.
    if requested_comparison_type(clean):
        return False
    if not parse_report_vintage_request(clean):
        return False
    return bool(
        _REPORT_COMPARISON_RE.search(clean)
        or _REPORT_VINTAGE_VALUE_RE.search(clean)
    )


def _report_comparison_preflight(question):
    """Ground broad report-vintage comparisons in the actual document catalog."""
    if not _is_report_vintage_request(question):
        return None
    request = parse_report_vintage_request(question)
    if not request:
        return None

    requested = [request.older_report_year, request.newer_report_year]
    requested_metrics = (
        set(normalize_query(question).get("metrics") or [])
        | report_metrics_in_question(question)
    )
    documents = list(
        Document.objects.filter(
            year__in=requested,
            document_type=Document.DocumentType.ANNUAL_REPORT,
            status=Document.Status.INGESTED,
        ).order_by("year", "document_type", "language")
    )
    by_year = {year: [] for year in requested}
    for document in documents:
        by_year[document.year].append(document)
    missing = [year for year, items in by_year.items() if not items]
    if missing:
        return {
            "answer": (
                "Comparaison impossible pour le moment : aucun rapport annuel "
                f"indexé n'est disponible pour {', '.join(map(str, missing))}."
            ),
            "tool": {"name": "document_catalog", "args": {"years": requested}},
            "sources": [],
        }

    annual_by_year = {
        year: min(
            items,
            key=lambda doc: (
                doc.document_type != Document.DocumentType.ANNUAL_REPORT,
                doc.language != Document.Language.FRENCH,
                doc.id,
            ),
        )
        for year, items in by_year.items()
    }
    try:
        comparison = compare_report_vintages(
            request.newer_report_year,
            request.older_report_year,
            request.exercise_year,
            requested_metrics or None,
        )
    except Exception:
        comparison = None
    if comparison:
        if requested_metrics:
            comparison = {
                **comparison,
                "rows": [
                    row for row in comparison["rows"]
                    if row.get("metric") in requested_metrics
                ],
            }
            selected_sources = {
                (comparison["newer_document"].id, row.get("newer_page"))
                for row in comparison["rows"]
                if row.get("newer_page") is not None
            } | {
                (comparison["older_document"].id, row.get("older_page"))
                for row in comparison["rows"]
                if row.get("older_page") is not None
            }
            comparison["sources"] = [
                source for source in comparison.get("sources") or []
                if (source.get("document_id"), source.get("page")) in selected_sources
            ]
            comparison["sources"] = list({
                (source.get("document_id"), source.get("page")): source
                for source in comparison["sources"]
            }.values())
            if not comparison["rows"]:
                metrics = ", ".join(sorted(requested_metrics))
                candidate_sources = []
                for side in ("older", "newer"):
                    candidate_sources.extend(
                        comparison.get("audit", {}).get(side, {}).get("candidates", [])
                    )
                candidate_sources = list({
                    (source.get("document_id"), source.get("page")): source
                    for source in candidate_sources
                    if source.get("document_id") is not None and source.get("page") is not None
                }.values())
                return {
                    "answer": (
                        f"Comparaison impossible pour **{metrics}** sur l'exercice "
                        f"**{request.exercise_year}** : aucune paire de valeurs "
                        f"traçables n'a été extraite à la fois du **Rapport "
                        f"{request.older_report_year}** et du **Rapport "
                        f"{request.newer_report_year}**. Cela ne signifie pas que les "
                        "valeurs sont identiques; la comparaison est non concluante."
                    ),
                    "tool": {
                        "name": "comparative_analysis_engine",
                        "args": {
                            "comparison_type": "report_vintage",
                            "status": "insufficient",
                            "exercise_year": request.exercise_year,
                            "newer_report_year": request.newer_report_year,
                            "older_report_year": request.older_report_year,
                        },
                    },
                    "sources": candidate_sources,
                }
        comparative_pack = build_report_vintage_pack(comparison)
        return {
            "answer": comparative_pack["answer"],
            "tool": {
                "name": "comparative_analysis_engine",
                "args": {
                    "comparison_type": "report_vintage",
                    "newer_report_year": request.newer_report_year,
                    "older_report_year": request.older_report_year,
                    "exercise_year": request.exercise_year,
                },
            },
            "sources": comparative_pack["sources"],
            "comparative_analysis": comparative_pack,
        }

    if requested_metrics:
        metrics = ", ".join(sorted(requested_metrics))
        return {
            "answer": (
                f"Comparaison impossible pour **{metrics}** sur l'exercice "
                f"**{request.exercise_year}** : aucune paire de valeurs traçables "
                f"n'a été extraite à la fois du **Rapport {request.older_report_year}** "
                f"et du **Rapport {request.newer_report_year}**. Cela ne signifie pas "
                "qu'aucun écart n'existe; la comparaison est non concluante."
            ),
            "tool": {
                "name": "comparative_analysis_engine",
                "args": {
                    "comparison_type": "report_vintage",
                    "status": "insufficient",
                    "exercise_year": request.exercise_year,
                    "newer_report_year": request.newer_report_year,
                    "older_report_year": request.older_report_year,
                },
            },
            "sources": [],
        }

    inventory = " ; ".join(
        f"**{document.title}** ({document.language.upper()})"
        for document in annual_by_year.values()
    )
    return {
        "answer": (
            f"Oui. Les documents nécessaires sont bien indexés : {inventory}.\n\n"
            "J'ai compris la demande comme une comparaison entre les valeurs de l'exercice "
            f"{request.exercise_year} reprises dans le rapport {request.newer_report_year} "
            f"et celles publiées dans le rapport {request.older_report_year}. Le terme "
            "**données** peut couvrir plusieurs "
            "tableaux. Précisez le KPI ou le tableau à contrôler, par exemple : chiffre "
            "d'affaires, résultat net, EBITDA, trésorerie, dette nette ou bilan."
        ),
        "tool": {"name": "document_catalog", "args": {"years": requested}},
        "sources": [],
    }


def _wants_report_comparison(question, history):
    """Keep report-vintage routing tied to the user's intent, not old answers."""
    if _is_report_vintage_request(question):
        return True
    clean = " ".join((question or "").split())
    if not (len(clean) <= 100 and _SHORT_FOLLOWUP_RE.match(clean)):
        return False
    previous_user = next(
        (
            message.get("content", "")
            for message in reversed(history or [])
            if message.get("role") == "user" and message.get("content")
        ),
        "",
    )
    return _is_report_vintage_request(previous_user)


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


def _chart_followup_query(question, history):
    """Resolve vague chart follow-ups against the previous financial series.

    A message such as ``fais moi un graphique pour ses valeurs`` is not a
    narrative-analysis request.  It refers to the table returned immediately
    before it.  Resolve that reference before query intelligence sees the
    message, otherwise a specialised engine can capture the follow-up first.
    """
    clean = " ".join((question or "").split())
    if not _CHART_KEYWORDS.search(clean):
        return None
    has_previous_value_reference = bool(re.search(
        r"\b(?:ses|ces)\s+(?:valeurs?|chiffres?|donn(?:e|é)es?)\b|"
        r"\bce\s+tableau\b|\b(?:pour|avec)\s+(?:les|ces)\s+(?:valeurs?|chiffres?|donn(?:e|é)es?)\b",
        clean,
        re.IGNORECASE,
    ))
    history = history or []
    previous_assistant = next(
        (message for message in reversed(history) if message.get("role") == "assistant"),
        None,
    )
    previous_user = next(
        (message for message in reversed(history) if message.get("role") == "user"),
        None,
    )
    previous_answer = (previous_assistant or {}).get("content", "")
    previous_user_question = (previous_user or {}).get("content", "")

    # Prefer the actual table, but keep the routing deterministic when the
    # persisted answer was rendered as a financial card instead of Markdown.
    # The previous user request and the answer marker together prevent a
    # narrative answer from being mistaken for a financial series.
    previous_series = _extract_series_from_history_table(history)
    previous_answer_is_financial = bool(re.search(
        r"données disponibles pour|analyse financière vérifiée|"
        r"financial_series_tool|\|\s*année\s*\|",
        previous_answer,
        re.IGNORECASE,
    ))
    previous_metric = _canonical_metric(previous_user_question)
    if not previous_series and not (previous_answer_is_financial and previous_metric):
        return None

    # A short follow-up such as "fais moi un graphe" still refers to the
    # immediately preceding financial table.  Only inherit the table when the
    # user did not name another KPI; an explicit "graphe de l'EBITDA" must
    # start its own query instead.
    if not has_previous_value_reference and _canonical_metric(clean):
        return None

    metric = previous_metric or next(
        (
            _canonical_metric(message.get("content", ""))
            for message in reversed(history)
            if message.get("content") and _canonical_metric(message.get("content", ""))
        ),
        None,
    )
    if not metric:
        return None
    label = _CONTEXT_METRIC_LABELS.get(metric, metric)
    # Preserve the exact period from the preceding validated table. Without
    # this, a vague follow-up can fall back to the default latest five years
    # and silently drop an explicitly requested first year such as 2020.
    previous_labels = (
        previous_series.get("labels", [])
        if isinstance(previous_series, dict)
        else [point.get("year") for point in (previous_series or []) if isinstance(point, dict)]
    )
    previous_years = sorted({
        int(label)
        for label in previous_labels
        if str(label).isdigit()
    })
    if len(previous_years) >= 2:
        return f"{clean} pour {label} entre {previous_years[0]} et {previous_years[-1]}"
    return f"{clean} pour {label}"


def _is_report_pdf_confirmation(question: str) -> bool:
    return bool(_REPORT_CONFIRMATION_RE.search(question or ""))


def _is_report_revision_request(question: str) -> bool:
    return bool(_REPORT_REVISION_RE.search(question or ""))


def _is_report_tool_interaction(interaction: AgentInteraction) -> bool:
    if interaction.tool_calls.filter(tool_name="financial_report_generator").exists():
        return True
    return (interaction.final_answer or "").lstrip().startswith("# Rapport financier HPS")


def _latest_report_draft(conversation: Conversation) -> AgentInteraction | None:
    for interaction in conversation.interactions.order_by("-created_at").prefetch_related("tool_calls"):
        if _is_report_tool_interaction(interaction) and "Le rapport PDF est prêt" not in (interaction.final_answer or ""):
            return interaction
    return None


def _strip_report_draft_footer(markdown: str) -> str:
    return (markdown or "").split("\n\n---\n**Brouillon du rapport généré.**", 1)[0].strip()


def _with_report_draft_footer(markdown: str) -> str:
    clean = _strip_report_draft_footer(markdown)
    return f"{clean}{_REPORT_DRAFT_FOOTER}"


def _latest_chart_markdown(conversation: Conversation) -> str | None:
    for interaction in conversation.interactions.order_by("-created_at"):
        match = _MARKDOWN_CHART_RE.search(interaction.final_answer or "")
        if match:
            return match.group(0)
    return None


def _report_charts_from_brief(brief: dict, configuration: dict) -> tuple[str, list[dict]]:
    """Render selected report charts from validated KPI series after HITL approval."""
    selected = set(configuration.get("sections") or [])
    if not configuration.get("include_charts", "charts" in selected) or "charts" not in selected:
        return "", []
    chart_type = configuration.get("chart_type") or "bar"
    colors = configuration.get("chart_colors") or ["violet", "bleu", "turquoise", "orange"]
    markdown, calls = [], []
    comparative_chart_data = {
        item.get("metric"): item
        for item in ((brief.get("comparative_analysis") or {}).get("chart_data") or [])
        if isinstance(item, dict) and item.get("metric")
    }
    candidates = brief.get("key_metrics") or list(comparative_chart_data.values())
    for index, metric in enumerate(candidates[:6]):
        points = metric.get("series") or metric.get("points") or []
        labels, values = [], []
        for point in points:
            if not isinstance(point, dict) or point.get("year") is None:
                continue
            raw_value = point.get("value")
            value = float(raw_value) if isinstance(raw_value, (int, float)) else _parse_french_number(
                point.get("display_value") or point.get("formatted_value") or point.get("value_display") or ""
            )
            if value is None:
                continue
            labels.append(str(point["year"]))
            values.append(value)
        if len(labels) < 2:
            fallback = comparative_chart_data.get(metric.get("metric")) or {}
            fallback_labels = fallback.get("labels") or []
            fallback_values = fallback.get("values") or []
            if len(fallback_labels) >= 2 and len(fallback_labels) == len(fallback_values):
                labels = [str(label) for label in fallback_labels]
                values = [float(value) for value in fallback_values]
        if len(labels) < 2:
            continue
        fallback = comparative_chart_data.get(metric.get("metric")) or {}
        title = str(
            metric.get("label") or fallback.get("label")
            or metric.get("metric") or "Indicateur"
        )
        color = colors[index % len(colors)] if colors else "violet"
        rendered = render_chart_tool(
            chart_type=chart_type,
            labels=labels,
            values=values,
            title=title,
            ylabel=title,
            color=color,
            colors=[color] * len(values),
        )
        if rendered.get("error") or not rendered.get("path"):
            continue
        markdown.extend([f"### {title}", f"![Graphique {title}]({rendered['path']})"])
        calls.append({
            "name": "chart_tool",
            "args": {"chart_type": chart_type, "labels": labels, "values": values, "title": title, "color": color},
        })
    return "\n\n".join(markdown), calls


def _export_interaction_report(interaction: AgentInteraction) -> dict:
    plan = interaction.plan or {}
    generated = plan.get("financial_report") or {}
    if not generated:
        generated = (((plan.get("workflow") or {}).get("financial_report")) or {})
    brief = generated.get("brief") or {}
    title = brief.get("title") or "Rapport financier HPS"
    markdown = _strip_report_draft_footer(interaction.final_answer)
    report_format = str(
        (((brief.get("report_plan") or {}).get("options") or {}).get("format")) or "pdf"
    ).lower()
    exporter = {
        "word": export_markdown_report_to_docx,
        "markdown": export_markdown_report,
    }.get(report_format, export_markdown_report_to_pdf)
    exported = exporter(
        markdown,
        title=title,
        filename_prefix=f"rapport_financier_hps_interaction_{interaction.id}",
    )
    exported.setdefault("format", report_format if report_format in {"word", "markdown"} else "pdf")
    exported["interaction_id"] = interaction.id
    return exported


def _recover_chart_from_history(question, input_messages):
    details = _chart_request_details(question)
    if not details or not details.get("chart_type") or not details.get("colors"):
        return None
    series = _extract_series_from_history_table(input_messages)
    if not series:
        return None
    # In the normal chat flow one selected colour applies to the whole
    # series. A one-item ``colors`` list is interpreted by the chart tool as
    # one colour per label, so it can reject the request and reopen the picker.
    chart_colors = details["colors"] if len(details["colors"]) > 1 else None
    chart = render_chart_tool(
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
    }


def _collect_current_turn_tools(messages, result):
    """Combine LangChain calls and structured router calls for this response.

    SmartRouter returns multi-hop tools outside ``messages``. They must be
    visible before chart recovery runs, otherwise a valid chart produced by
    the current workflow can be replaced by an unrelated table from history.
    """
    message_tools = [
        {"name": call.get("name"), "args": call.get("args")}
        for message in messages
        for call in (getattr(message, "tool_calls", None) or [])
    ]
    return message_tools + list(result.get("tools") or [])


def _can_recover_chart_from_history(result, chart_generated):
    """History is only a fallback when the current turn has no own series."""
    return not chart_generated and not result.get("series") and not result.get("workflow")


def _chart_series_metadata(series):
    """Return a stable API summary for single- and multi-series charts."""
    if isinstance(series, list):
        labels = [
            item.get("label") or item.get("metric")
            for item in series
            if isinstance(item, dict) and (item.get("label") or item.get("metric"))
        ]
        return len(series), labels
    if isinstance(series, dict):
        labels = series.get("labels") or []
        return len(labels), labels
    return 0, []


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
_FAST_METRIC_ARTICLES = {
    "liabilities": "Les",
    "equity": "Les",
    "cash": "La",
    "net_debt": "La",
    "operating_margin": "La",
    "net_margin": "La",
    "ebitda_margin": "La",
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
_DOCUMENT_QUERY_KEYWORDS = re.compile(
    r"stratégi\w*|risqu\w*|\brse\b|\besg\b|gouvernance|expansion|international\w*|"
    r"rapport\w*|document\w*|commentaire de gestion",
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

    count = extract_latest_year_count(q)
    if count is not None:
        if not 1 <= count <= 20:
            return None
        latest = (
            FinancialMetric.objects.filter(
                metric_name=metric_key,
                reliable=True,
                extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
            ).order_by("-year").values_list("year", flat=True).first()
        )
        return list(range(latest - count + 1, latest + 1)) if latest is not None else None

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
    # It must also yield to the mixed router when a concrete financial KPI or a
    # documentary topic is present. Otherwise "cours et ROE" was answered with
    # the market snapshot only, silently dropping the second half.
    if (
        _CHART_KEYWORDS.search(question)
        or not _MARKET_KEYWORDS.search(question)
        or _canonical_metric(question)
        or _DOCUMENT_QUERY_KEYWORDS.search(question)
    ):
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


def _fast_valuation_preflight(question, query_intelligence=None):
    """Answer standalone valuation questions with one deterministic tool call."""
    if not VALUATION_KEYWORDS.search(question or ""):
        return None
    if query_intelligence and query_intelligence.get("recommended_workflow") != "valuation_workflow":
        return None

    data = valuation_tool()
    if data.get("error"):
        return {
            "answer": data["error"],
            "tool": {"name": "valuation_tool", "args": {}},
            "sources": [],
        }

    lines = ["**Valorisation et solidité financière de HPS :**", ""]
    if re.search(r"altman|score\s+z|z-score", question, re.IGNORECASE):
        score = data.get("altman_z")
        if score is None:
            lines.append(f"Le score Altman Z n'est pas calculable : {data.get('altman_z_note', 'composants incomplets')}.")
        else:
            lines.extend([
                f"- Score Altman Z : **{score:.2f}**".replace(".", ","),
                f"- Exercice de référence : **{data.get('altman_z_basis_year')}**",
                f"- Zone : **{data.get('altman_z_zone')}**",
                "",
                "Formule appliquée aux entreprises cotées : "
                "`1,2 x fonds de roulement/actifs + 1,4 x réserves/actifs + "
                "3,3 x EBIT/actifs + 0,6 x capitalisation/dettes totales + ventes/actifs`.",
                "",
                data.get("altman_z_note", ""),
            ])
    if re.search(r"ev\s*/?\s*ebitda", question, re.IGNORECASE):
        multiple = data.get("ev_ebitda")
        if multiple is None:
            lines.append(f"EV/EBITDA indisponible : {data.get('ev_ebitda_note', 'données incomplètes')}.")
        else:
            lines.extend([
                f"- EV/EBITDA : **{multiple:.2f}x**".replace(".", ","),
                f"- Exercice EBITDA/dette nette : **{data.get('ev_ebitda_basis_year')}**",
                data.get("ev_ebitda_note", ""),
            ])
    lines.extend([
        "",
        f"Capitalisation utilisée : **{_format_market_amount(data.get('market_cap'))}**, "
        f"récupérée le `{data.get('market_cap_scraped_at', 'date indisponible')}`.",
    ])
    return {
        "answer": "\n".join(line for line in lines if line is not None),
        "tool": {"name": "valuation_tool", "args": {}},
        "sources": [],
    }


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


def _candidate_sources_from_series(series):
    return [
        {
            "document_id": entry.get("document_id"),
            "page": entry.get("page"),
            "year": entry.get("publication_year") or entry.get("year"),
            "source": entry.get("source"),
            "quote": entry.get("text") or entry.get("quote", ""),
            "section": entry.get("section"),
            "rank": entry.get("rank"),
            "verified": False,
            "evidence_status": "candidate",
            "used_in_answer": False,
            "candidate_for": entry.get("candidate_for"),
            "candidate_year": entry.get("candidate_year"),
        }
        for entry in getattr(series, "candidate_sources", [])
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
            source += f", page {entry['page']}"
        lines.append(f"| {entry['year']} | {_format_chart_value(entry['value'])} | **{source}** |")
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

    # One contract for every KPI question: validated DB first, then focused
    # hybrid retrieval for an absent year. ``financial_series_tool`` performs
    # that fallback and still rejects any number absent from its own quote.
    series = financial_series_tool(question, years)
    if not series:
        label = _FAST_METRIC_LABELS.get(metric_key, metric_key)
        article = _FAST_METRIC_ARTICLES.get(metric_key, "Le").lower()
        candidate_sources = _candidate_sources_from_series(series)
        candidate_note = (
            " Des références documentaires ont été retrouvées et sont affichées "
            "comme sources candidates, mais elles ne valident pas encore ce chiffre."
            if candidate_sources else ""
        )
        return {
            "answer": (
                f"Aucune donnée validée n'est disponible pour {article} {label} "
                f"de HPS en {years[0]}.{candidate_note}"
            ),
            "tool": {"name": "financial_series_tool", "args": {"metric_description": question, "years": years}},
            "sources": candidate_sources,
        }
    entry = series[0]
    year = entry.get("year") or years[0]
    label = _FAST_METRIC_LABELS.get(metric_key, metric_key)
    article = _FAST_METRIC_ARTICLES.get(metric_key, "Le")
    value = _format_metric_value(metric_key, entry["value"])
    source = entry.get("source") or "Rapport HPS"
    if entry.get("page"):
        source += f", page {entry['page']}"
    return {
        "answer": f"{article} {label} de HPS en {year} était de **{value}**, selon le **{source}**.",
        "tool": {"name": "financial_series_tool", "args": {"metric_description": question, "years": years}},
        "sources": _sources_from_series(series),
    }


def _fast_chart_preflight(question, input_messages, force_chart=False):
    """Run the generic capability planner before invoking an LLM."""
    # A relationship analysis with a visualization needs the multi-hop router:
    # the fast chart path would otherwise render the numeric series immediately
    # and silently discard the documentary/causal part of the question.
    from documents.services.agent.multi_hop_workflow import should_use_multihop
    if not force_chart and (
        should_use_multihop(question) or should_use_comparative_workflow(question)
    ):
        return None
    # The planner can produce a fast financial series for a question that also
    # asks for market data (for example "cours et ROE"). Let the router see
    # both domains instead of silently returning only the series.
    if not force_chart and _MARKET_KEYWORDS.search(question) and _canonical_metric(question):
        return None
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
        elif kind == "document":
            from documents.services.agent.agents.specialists import build_document_agent
            _AGENTS[kind] = build_document_agent()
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
                    "extraction_method": c.get("extraction_method") or c.get("source_mode"),
                    "confidence": c.get("confidence"),
                    "metric_name": c.get("metric_name"),
                    "verified": bool(c.get("verified")),
                    "evidence_status": c.get("evidence_status") or (
                        "verified" if c.get("verified") else "partial"
                    ),
                    "used_in_answer": c.get("used_in_answer", True),
                })
    return sources


@csrf_exempt
@_json_error_boundary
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

    t0 = time.time()

    # Conversation memory: the frontend resends prior {role, content} turns
    # (see App.jsx::buildHistory) on every call, since the agent graph itself
    # is stateless across separate invoke()s. Only user/assistant roles are
    # trusted here; anything else is dropped rather than passed to the LLM.
    raw_history = _conversation_history(conversation, data.get("history") or [])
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

    latest_report = _latest_report_draft(conversation)
    if latest_report and _is_report_pdf_confirmation(question):
        elapsed = round(time.time() - t0, 1)
        exported = _export_interaction_report(latest_report)
        format_label = {"pdf": "PDF", "word": "Word", "markdown": "Markdown"}.get(
            exported.get("format"), "financier"
        )
        answer = (
            f"Le rapport {format_label} est prêt : "
            f"[Télécharger le rapport financier]({exported['url']})."
        )
        interaction = AgentInteraction.objects.create(
            conversation=conversation,
            question=question,
            model_name="financial_report_export",
            plan={"draft_interaction_id": latest_report.id, "report_file": exported},
            final_answer=answer,
            sources=latest_report.sources or [],
            elapsed_seconds=elapsed,
        )
        ToolCall.objects.create(
            interaction=interaction,
            tool_name="financial_report_export",
            tool_input={"draft_interaction_id": latest_report.id},
            tool_output=exported,
            step_order=1,
        )
        conversation.save()
        return JsonResponse({
            "answer": answer,
            "tools": [{"name": "financial_report_export", "args": {"draft_interaction_id": latest_report.id}}],
            "sources": latest_report.sources or [],
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "interaction_id": interaction.id,
            "chart_choice_needed": False,
            "chart_series_count": 0,
            "chart_series_labels": [],
            "report_file_url": exported["url"],
            "report_pdf_url": exported["url"],
            "report_filename": exported["filename"],
            "report_format": exported.get("format", "pdf"),
            "report_ready": True,
        })

    if latest_report and _is_report_revision_request(question):
        elapsed = round(time.time() - t0, 1)
        chart_markdown = _latest_chart_markdown(conversation) if _CHART_KEYWORDS.search(question) else None
        revised = revise_financial_report_draft(
            _strip_report_draft_footer(latest_report.final_answer),
            question,
            chart_markdown=chart_markdown,
        )
        answer = _with_report_draft_footer(revised["answer"])
        interaction = AgentInteraction.objects.create(
            conversation=conversation,
            question=question,
            model_name="financial_report_revision",
            plan={"draft_interaction_id": latest_report.id, "mode": revised.get("mode")},
            final_answer=answer,
            sources=latest_report.sources or [],
            elapsed_seconds=elapsed,
        )
        ToolCall.objects.create(
            interaction=interaction,
            tool_name="financial_report_generator",
            tool_input={"mode": "revision", "draft_interaction_id": latest_report.id},
            step_order=1,
        )
        conversation.save()
        return JsonResponse({
            "answer": answer,
            "tools": [{"name": "financial_report_generator", "args": {"mode": "revision"}}],
            "sources": latest_report.sources or [],
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "interaction_id": interaction.id,
            "chart_choice_needed": False,
            "chart_series_count": 0,
            "chart_series_labels": [],
            "report_draft": True,
            "query_intelligence": {"workflow": "financial_report_revision"},
        })

    # Resolve references such as "fais un graphique pour ses valeurs" before
    # the intent routers run.  The previous turn may contain a perfectly good
    # financial table; routing the follow-up to narrative analysis loses that
    # table and produces a false "précisez le KPI" response.
    chart_followup_question = _chart_followup_query(question, workflow_history)
    intelligence_question = chart_followup_question or question
    initial_intelligence = analyze_query(intelligence_question)
    effective_question = _resolve_contextual_followup(
        initial_intelligence["corrected_query"], workflow_history
    )
    query_intelligence = analyze_query(
        chart_followup_question or question,
        analysis_query=chart_followup_question or effective_question,
    )
    effective_question = (
        chart_followup_question
        if chart_followup_question
        else query_intelligence["normalized_query"]
    )
    # Query intelligence may normalize away presentation words such as
    # "graphe" while retaining the KPI and period. Keep a separate routing
    # query so a chart request cannot fall through to the plain financial
    # series or narrative router. The normalized query remains the canonical
    # text stored in the agent context.
    chart_routing_question = effective_question
    if (
        _CHART_KEYWORDS.search(question or "")
        and not _CHART_KEYWORDS.search(chart_routing_question or "")
    ):
        chart_routing_question = f"{chart_routing_question} graphique"
    input_messages.append({"role": "user", "content": effective_question})

    if query_intelligence["requires_clarification"]:
        elapsed = round(time.time() - t0, 1)
        answer = query_intelligence["clarification_message"]
        interaction = AgentInteraction.objects.create(
            conversation=conversation,
            question=question,
            model_name="query_intelligence",
            plan={"query_intelligence": query_intelligence},
            final_answer=answer,
            sources=[],
            elapsed_seconds=elapsed,
        )
        conversation.save()
        return JsonResponse({
            "answer": answer,
            "tools": [],
            "sources": [],
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "chart_choice_needed": False,
            "chart_series_count": 0,
            "chart_series_labels": [],
            "requires_clarification": True,
            "query_intelligence": query_intelligence,
        })

    execution_kind = kind
    if kind == "multi":
        execution_kind = {
            "financial_workflow": "financial",
            "document_agent": "document",
        }.get(query_intelligence["recommended_workflow"], "multi")
        if should_use_comparative_workflow(effective_question):
            execution_kind = "multi"

    report_comparison = (
        _report_comparison_preflight(effective_question)
        if _wants_report_comparison(
            query_intelligence["corrected_query"], workflow_history
        )
        else None
    )
    if report_comparison:
        elapsed = round(time.time() - t0, 1)
        tool_call = report_comparison["tool"]
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            plan={"query_intelligence": query_intelligence},
            final_answer=report_comparison["answer"], sources=report_comparison.get("sources", []),
            elapsed_seconds=elapsed,
        )
        ToolCall.objects.create(
            interaction=interaction,
            tool_name=tool_call["name"],
            tool_input=tool_call.get("args") or {},
            step_order=1,
        )
        conversation.save()
        return JsonResponse({
            "answer": report_comparison["answer"],
            "tools": [tool_call],
            "sources": report_comparison.get("sources", []),
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "chart_choice_needed": False,
            "chart_series_count": 0,
            "chart_series_labels": [],
            "query_intelligence": query_intelligence,
        })

    fast_valuation = _fast_valuation_preflight(
        effective_question, query_intelligence
    )
    if fast_valuation:
        elapsed = round(time.time() - t0, 1)
        tool_call = fast_valuation["tool"]
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            plan={"query_intelligence": query_intelligence},
            final_answer=fast_valuation["answer"], sources=[],
            elapsed_seconds=elapsed,
        )
        ToolCall.objects.create(
            interaction=interaction,
            tool_name=tool_call["name"],
            tool_input=tool_call.get("args") or {},
            step_order=1,
        )
        conversation.save()
        return JsonResponse({
            "answer": fast_valuation["answer"],
            "tools": [tool_call],
            "sources": [],
            "elapsed": elapsed,
            "conversation_id": conversation.id,
            "chart_choice_needed": False,
            "chart_series_count": 0,
            "chart_series_labels": [],
            "query_intelligence": query_intelligence,
        })

    report_requested = (
        query_intelligence.get("intent") == "financial_report_generation"
        or should_generate_financial_report(effective_question)
    )
    # Keep the raw presentation intent available for routing. Query
    # intelligence is allowed to normalize "graphe" away for KPI matching,
    # but a chart request must never be consumed by the one-number KPI path.
    chart_requested = bool(_CHART_KEYWORDS.search(question or ""))
    claim_verification_requested = (
        query_intelligence.get("intent") == "management_claim_verification"
        or should_verify_management_claim(effective_question)
    )

    # A claim-verification request may contain one or several KPI names, but it
    # is not a KPI lookup. Keep it on the StateGraph so retrieval, evidence
    # verification and the claim engine can produce a verdict instead of only
    # returning the first matching number.
    fast_metric = (
        None
        if report_requested or claim_verification_requested or chart_requested
        else _fast_metric_preflight(effective_question)
    )
    if fast_metric:
        elapsed = round(time.time() - t0, 1)
        fast_tools = [fast_metric["tool"]]
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            plan={"query_intelligence": query_intelligence},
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
            "query_intelligence": query_intelligence,
        })

    fast_market = None if chart_requested else _fast_market_preflight(effective_question)
    if fast_market:
        elapsed = round(time.time() - t0, 1)
        fast_tools = [fast_market["tool"]]
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            plan={"query_intelligence": query_intelligence},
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
            "query_intelligence": query_intelligence,
        })

    # Report Builder owns its chart configuration and human-in-the-loop
    # choices. Do not let the normal chat chart preflight consume that request
    # or leak its picker into the report workflow.
    fast_chart = (
        None
        if report_requested
        else _fast_chart_preflight(
            chart_routing_question,
            workflow_history,
            force_chart=bool(chart_followup_question),
        )
    )
    if fast_chart:
        elapsed = round(time.time() - t0, 1)
        fast_tools = fast_chart.get("tools") or [fast_chart["tool"]]
        fast_chart_generated = fast_chart["tool"]["name"] == "chart_tool"
        fast_series = fast_chart.get("series") or {}
        interaction = AgentInteraction.objects.create(
            conversation=conversation, question=question, model_name=kind,
            plan={"query_intelligence": query_intelligence},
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
            "query_intelligence": query_intelligence,
        })

    try:
        result = _get_agent(execution_kind).invoke({"messages": input_messages})
    except Exception as exc:  # surface any agent error to the page instead of a 500
        return JsonResponse({
            "error": f"{type(exc).__name__}: {exc}",
            "query_intelligence": query_intelligence,
        }, status=500)

    messages = result["messages"]
    tools = _collect_current_turn_tools(messages, result)
    final_answer = messages[-1].content
    chart_generated = any(t["name"] == "chart_tool" for t in tools)
    has_fake_chart_markdown = bool(_MARKDOWN_CHART_RE.search(final_answer or "")) and not chart_generated
    recovered_series = result.get("series")
    if (
        _can_recover_chart_from_history(result, chart_generated)
        and (has_fake_chart_markdown or _CHART_KEYWORDS.search(effective_question))
    ):
        recovered = _recover_chart_from_history(effective_question, input_messages)
        if recovered:
            final_answer = recovered["answer"]
            tools.append(recovered["tool"])
            chart_generated = True
            recovered_series = recovered.get("series")
    if chart_generated and _ANALYSIS_KEYWORDS.search(effective_question):
        chart_args = next(
            (tool.get("args") or {} for tool in reversed(tools) if tool.get("name") == "chart_tool"),
            None,
        )
        analysis = _chart_analysis_from_args(effective_question, chart_args)
        if analysis and "Analyse rapide" not in (final_answer or ""):
            final_answer = f"{final_answer}{analysis}"
    # Detected from the actual tool trace rather than asking the LLM to emit an
    # exact literal tag: tested live, the 9B model reliably ASKS for chart
    # type/color in prose (as instructed) but never reliably appends a fixed
    # marker string — a known small-model weakness for verbatim output. A
    # chart was requested and never actually generated this turn iff the
    # question names a chart and no chart_tool call is in the trace.
    chart_choice_needed = not chart_generated and (
        bool(_CHART_KEYWORDS.search(effective_question)) or bool(_CHART_CHOICE_ANSWER_RE.search(final_answer))
    )
    if result.get("chart_choice_needed") is not None:
        chart_choice_needed = bool(result["chart_choice_needed"])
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
    elapsed = round(time.time() - t0, 1)
    workflow_payload = result.get("workflow") or {}
    prepared_report = workflow_payload.get("financial_report") or {}
    report_plan = (prepared_report.get("brief") or {}).get("report_plan") or {}
    report_plan_pending = prepared_report.get("mode") == "awaiting_human_validation"
    if report_plan_pending:
        # Chart configuration belongs to the report form for this turn.
        chart_choice_needed = False
    is_report_draft = any(t.get("name") == "financial_report_generator" for t in tools)
    if is_report_draft:
        final_answer = _with_report_draft_footer(final_answer)

    # Journal this call the same way the ask/ask_multi CLI commands do (see
    # management/commands/ask.py, ask_multi.py) — until now only the CLI path
    # wrote AgentInteraction/ToolCall rows, so every question asked through the
    # actual chat UI left zero audit trail. This closes that gap.
    interaction = AgentInteraction.objects.create(
        conversation=conversation, question=question, model_name=kind,
        plan={"query_intelligence": query_intelligence, "workflow": workflow_payload},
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

    chart_series_count, chart_series_labels = _chart_series_metadata(
        recovered_series
    )

    return JsonResponse({
        "answer": final_answer,
        "tools": tools,
        "sources": sources,
        "elapsed": elapsed,
        "conversation_id": conversation.id,
        "interaction_id": interaction.id,
        "chart_choice_needed": chart_choice_needed,
        "chart_series_count": chart_series_count,
        "chart_series_labels": chart_series_labels,
        "report_draft": is_report_draft,
        "report_plan_pending": report_plan_pending,
        "report_plan": report_plan if report_plan_pending else None,
        "workflow": result.get("workflow"),
        "query_intelligence": query_intelligence,
    })


@csrf_exempt
def report_generate_api(request):
    """Generate a report draft from a plan explicitly validated by the user."""
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)
    try:
        data = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "invalid JSON"}, status=400)
    conversation = Conversation.objects.filter(pk=data.get("conversation_id")).first()
    if conversation is None:
        return JsonResponse({"error": "conversation introuvable"}, status=404)
    interaction = AgentInteraction.objects.filter(
        pk=data.get("interaction_id"), conversation=conversation
    ).first()
    if interaction is None:
        return JsonResponse({"error": "plan de rapport introuvable"}, status=404)
    workflow = (interaction.plan or {}).get("workflow") or {}
    prepared = workflow.get("financial_report") or {}
    brief = prepared.get("brief")
    if not brief or prepared.get("mode") != "awaiting_human_validation":
        return JsonResponse({"error": "ce plan n'attend pas de validation"}, status=409)

    started = time.time()
    configuration = data.get("configuration") or {}
    chart_markdown, chart_calls = _report_charts_from_brief(brief, configuration)
    selected_sections = set(configuration.get("sections") or [])
    charts_requested = (
        "charts" in selected_sections
        and configuration.get("include_charts", True)
    )
    if charts_requested and not chart_markdown:
        return JsonResponse({
            "error": (
                "Les graphiques ont été sélectionnés, mais aucune série KPI "
                "contenant au moins deux valeurs validées n'a pu être rendue."
            ),
        }, status=422)
    if chart_markdown:
        brief = dict(brief)
        brief["chart_markdown"] = chart_markdown
    generated = generate_financial_report_from_brief(
        brief, configuration
    )
    answer = _with_report_draft_footer(generated["answer"])
    plan = {
        "source_plan_interaction_id": interaction.id,
        "report_configuration": generated["brief"].get("report_plan"),
        "financial_report": generated,
    }
    interaction.model_name = "financial_report_generator"
    interaction.plan = plan
    interaction.final_answer = answer
    interaction.elapsed_seconds = round(time.time() - started, 1)
    interaction.save(
        update_fields=["model_name", "plan", "final_answer", "elapsed_seconds"]
    )
    interaction.tool_calls.all().delete()
    for step, chart_call in enumerate(chart_calls, start=1):
        ToolCall.objects.create(
            interaction=interaction,
            tool_name=chart_call["name"],
            tool_input=chart_call["args"],
            step_order=step,
        )
    ToolCall.objects.create(
        interaction=interaction,
        tool_name="financial_report_generator",
        tool_input={
            "source_plan_interaction_id": interaction.id,
            "configuration": configuration,
        },
        step_order=len(chart_calls) + 1,
    )
    conversation.save()
    return JsonResponse({
        "answer": answer,
        "tools": chart_calls + [{"name": "financial_report_generator", "args": {"mode": generated["mode"]}}],
        "sources": interaction.sources or [],
        "elapsed": interaction.elapsed_seconds,
        "conversation_id": conversation.id,
        "interaction_id": interaction.id,
        "report_draft": True,
        "report_plan_pending": False,
        "report_configuration": generated["brief"].get("report_plan"),
    })


@csrf_exempt
def report_export_pdf(request):
    """Export the latest validated report in its selected delivery format."""
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)
    try:
        data = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "invalid JSON"}, status=400)
    conversation = Conversation.objects.filter(pk=data.get("conversation_id")).first()
    if conversation is None:
        return JsonResponse({"error": "conversation introuvable"}, status=404)
    interaction = None
    if data.get("interaction_id"):
        interaction = AgentInteraction.objects.filter(
            pk=data["interaction_id"], conversation=conversation
        ).prefetch_related("tool_calls").first()
    interaction = interaction or _latest_report_draft(conversation)
    if interaction is None:
        return JsonResponse({"error": "aucun brouillon de rapport à exporter"}, status=404)
    exported = _export_interaction_report(interaction)
    return JsonResponse(exported)


def report_file(request):
    filename = Path(request.GET.get("filename", "")).name
    if not filename:
        return JsonResponse({"error": "filename manquant"}, status=400)
    path = REPORTS_DIR / filename
    if not path.exists() or not path.is_file():
        return JsonResponse({"error": "rapport introuvable"}, status=404)
    content_types = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".md": "text/markdown; charset=utf-8",
    }
    content_type = content_types.get(path.suffix.lower(), "application/octet-stream")
    response = HttpResponse(path.read_bytes(), content_type=content_type)
    disposition = "inline" if path.suffix.lower() in {".pdf", ".md"} else "attachment"
    response["Content-Disposition"] = f'{disposition}; filename="{filename}"'
    return response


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
            "report_draft": _is_report_tool_interaction(interaction),
            "report_plan_pending": (
                (((interaction.plan or {}).get("workflow") or {}).get("financial_report") or {}).get("mode")
                == "awaiting_human_validation"
            ),
            "report_plan": (
                (((((interaction.plan or {}).get("workflow") or {}).get("financial_report") or {}).get("brief") or {}).get("report_plan"))
            ),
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
    quote = (request.GET.get("quote") or "").strip()
    if not document_id or not page_param:
        return JsonResponse({"error": "document_id et page requis"}, status=400)
    try:
        page = int(page_param)
        document = Document.objects.get(pk=document_id)
    except (Document.DoesNotExist, ValueError):
        return JsonResponse({"error": "document ou page invalide"}, status=404)

    import pypdfium2 as pdfium  # heavy import, deferred until actually needed
    from PIL import Image, ImageDraw

    try:
        with _pdfium_lock:
            pdf = pdfium.PdfDocument(document.file_path)
            total_pages = len(pdf)
            if not (1 <= page <= total_pages):
                return JsonResponse({"error": f"page hors limites (1-{total_pages})"}, status=400)
            pdf_page = pdf[page - 1]
            # scale=2.0: sharp enough to read table figures on screen without a huge payload.
            scale = 2.0
            image = pdf_page.render(scale=scale).to_pil()
            highlighted = False

            if quote:
                text_page = pdf_page.get_textpage()
                cleaned_quote = re.sub(r"[*_`#|]+", " ", quote)
                cleaned_quote = re.sub(r"\s+", " ", cleaned_quote).strip()
                words = cleaned_quote.split()
                candidates = []

                # Prefer the exact passage, then progressively shorter fragments.
                # Short fragments make table cells and line-wrapped PDF text searchable
                # while still being specific enough to avoid marking an unrelated value.
                if 2 <= len(words) <= 28:
                    candidates.append(cleaned_quote)
                for size in (14, 10, 7, 5, 3, 2):
                    if len(words) < size:
                        continue
                    starts = (0, max(0, (len(words) - size) // 2), len(words) - size)
                    candidates.extend(" ".join(words[start:start + size]) for start in starts)

                seen = set()
                match = None
                for candidate in candidates:
                    key = candidate.casefold()
                    if key in seen:
                        continue
                    seen.add(key)
                    searcher = text_page.search(candidate, match_case=False)
                    match = searcher.get_next()
                    searcher.close()
                    if match:
                        break

                if match:
                    char_index, char_count = match
                    rect_count = text_page.count_rects(char_index, char_count)
                    page_width, page_height = pdf_page.get_size()
                    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
                    marker = ImageDraw.Draw(overlay, "RGBA")
                    for rect_index in range(rect_count):
                        left, bottom, right, top = text_page.get_rect(rect_index)
                        x0 = max(0, int(left * scale) - 4)
                        y0 = max(0, int((page_height - top) * scale) - 3)
                        x1 = min(image.width, int(right * scale) + 4)
                        y1 = min(image.height, int((page_height - bottom) * scale) + 3)
                        marker.rounded_rectangle(
                            (x0, y0, x1, y1),
                            radius=4,
                            fill=(255, 224, 74, 104),
                            outline=(235, 174, 20, 190),
                            width=2,
                        )
                    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
                    highlighted = rect_count > 0
                text_page.close()
            pdf_page.close()
            pdf.close()
    except Exception as exc:
        return JsonResponse({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    response = HttpResponse(buf.getvalue(), content_type="image/png")
    # Exposed so the frontend's next/prev pagination knows its bounds without
    # a second round-trip; browsers hide custom headers from JS unless listed here.
    response["X-Total-Pages"] = str(total_pages)
    response["X-Passage-Highlighted"] = "1" if highlighted else "0"
    response["Access-Control-Expose-Headers"] = "X-Total-Pages, X-Passage-Highlighted"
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
