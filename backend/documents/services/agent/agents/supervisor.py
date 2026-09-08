"""Supervisor multi-agent (Phase 6b).

A hierarchical agent: the supervisor is itself a ReAct agent whose *tools are the
specialist agents*. This "specialists-as-tools" pattern is the reliable way to
coordinate a 9B model — the supervisor only decides *who* should handle a request
and *how to combine* their answers; it never reasons about figures or prose itself.

    User ──▶ Supervisor (qwen3.5:9b)
                 ├─ financial_analyst(task)  → Financial Agent  (figures, series, calc)
                 ├─ document_analyst(task)   → Document Agent    (strategy, risk, ESG)
                 └─ chart_tool(...)          → deterministic PNG

Typical flows:
  - "CA 2024 ?"                      → financial_analyst → synthèse
  - "stratégie RSE ?"               → document_analyst  → synthèse
  - "évolution du CA 2019→2024 + graphique" → financial_analyst → chart_tool → synthèse
  - "chiffres ET risques 2023"      → financial_analyst + document_analyst → synthèse

Every run is journaled (AgentInteraction / ToolCall) for auditability, capturing
which specialist the supervisor delegated to and in what order.
"""

import logging
import os
import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from documents.services.agent import tools as t
from documents.services.agent.analysis_workflow import run_analysis_workflow
from documents.services.agent.comparative_analysis import (
    should_use_comparative_workflow,
)
from documents.services.agent.multi_hop_workflow import (
    run_multihop_workflow,
    should_use_multihop,
)
from documents.services.agent.prompt_registry import get_prompt
from documents.services.agent.state_graph_workflow import (
    run_stategraph_multihop_workflow,
)
from documents.services.agent.agents.specialists import (
    MODEL,
    _llm,
    build_document_agent,
    build_financial_agent,
)

# Build each specialist once (they are stateless across questions) and reuse.
_financial = None
_document = None
logger = logging.getLogger(__name__)
USE_STATEGRAPH_MULTIHOP = os.environ.get(
    "USE_STATEGRAPH_MULTIHOP", "true"
).strip().lower() in {"1", "true", "yes", "on"}


def _run_relationship_workflow(question):
    """Use the repaired StateGraph, with the legacy engine as a safe fallback."""
    if USE_STATEGRAPH_MULTIHOP:
        try:
            result = run_stategraph_multihop_workflow(question)
            if result:
                return result
        except Exception:
            logger.exception("StateGraph multi-hop failed; using legacy workflow")
    return run_multihop_workflow(question)


def _financial_agent():
    global _financial
    if _financial is None:
        _financial = build_financial_agent()
    return _financial


def _document_agent():
    global _document
    if _document is None:
        # Tried: a 2nd Ollama instance (different port) for real OS-level
        # concurrency with the financial agent, instead of both queueing on
        # the single instance's -np 1 slot. Verdict: rejected. The toy
        # benchmark (plain generate calls) looked promising, but the real
        # flow also needs bge-m3 embeddings for retrieval — a 3rd model — and
        # two loaded qwen3.5:9b instances + embeddings exhausted this
        # machine's 24GB RAM, causing live 500 errors on /api/embed. Not
        # reproducible as "just slower" — it broke outright. Single instance
        # (build_document_agent() with no base_url) stays the supported path.
        _document = build_document_agent()
    return _document


@tool
def financial_analyst(task: str) -> str:
    """Délègue une question CHIFFRÉE à l'agent financier : chiffre d'affaires, résultat
    net, EBITDA, actifs, capitaux propres, croissance, CAGR, ratios, ou toute
    comparaison multi-années. Formule `task` comme une question autonome et complète
    (précise l'indicateur et la/les années). Renvoie une réponse chiffrée et sourcée."""
    result = _financial_agent().invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


@tool
def document_analyst(task: str) -> str:
    """Délègue une question QUALITATIVE à l'agent documentaire : stratégie, facteurs de
    risque, RSE/ESG, gouvernance, faits marquants, commentaires de gestion. Formule
    `task` comme une question autonome. Renvoie une synthèse sourcée."""
    result = _document_agent().invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


@tool
def chart_tool(chart_type: str, labels: list, values: list[float],
               title: str = "", ylabel: str = "", color: str = None,
               colors: list[str] = None) -> dict:
    """Génère un graphique à partir de séries DÉJÀ obtenues via `financial_analyst`,
    et renvoie le chemin du PNG.
    chart_type : 'bar', 'bar_horizontal', 'line', 'pie' ou 'area' — CELUI CHOISI PAR
    L'UTILISATEUR, jamais un défaut arbitraire.
    color : couleur choisie par l'utilisateur — un nom en français ('bleu', 'vert',
    'rouge', 'orange', 'violet', 'gris', 'jaune', 'turquoise', 'noir') ou un hex
    ('#1f4c73'). `colors` peut contenir une couleur par valeur quand l'utilisateur
    en choisit plusieurs. N'appelle cet outil qu'APRÈS avoir ces choix.
    labels = axe x (ex. années) ou noms des parts (pie), values = axe y ou tailles
    des parts (pie)."""
    return t.chart_tool(chart_type=chart_type, labels=labels, values=values,
                        title=title, ylabel=ylabel, color=color, colors=colors)


SUPERVISOR_PROMPT = get_prompt("supervisor")


def build_supervisor():
    """Create the supervisor ReAct graph bound to qwen3.5:9b and the specialist tools."""
    return create_react_agent(
        _llm(),
        [financial_analyst, document_analyst, chart_tool],
        prompt=SUPERVISOR_PROMPT,
    )


# --------------------------------------------------------------------------- #
# Smart router — skip the supervisor's own delegate+synthesize LLM calls for
# single-domain questions (the large majority in practice). The full supervisor
# (2 extra sequential LLM generations: one to decide who to call, one to
# rewrite the specialist's answer as a "synthesis") measured at 24-77s for a
# single fact; calling the matching specialist directly measured at ~8s for
# the same kind of question, with an equally complete, sourced answer — the
# specialists already produce chat-ready prose, nothing to add on top.
#
# Only genuinely mixed questions (both kinds of keyword present, or a chart
# requested — chart_tool is wired to the supervisor only, not to a specialist)
# still pay for the full path. Purely keyword-based, so it's instant (no LLM
# call) and errs toward the slower-but-safe full supervisor when unsure.
# --------------------------------------------------------------------------- #
_FINANCIAL_KEYWORDS = re.compile(
    r"chiffre d.affaires|résultat|revenu|ebitda|\bebit\b|actifs?|dettes?|passif|"
    r"capitaux propres|croissance|cagr|ratio|marge|\broe\b|\broa\b|montant|dividende|"
    r"rentabilit\w*|performance\w*|évolution|comparer|comparaison|variation|cash.?flow|trésorerie|"
    r"\brevenue\b|\bturnover\b|\bsales\b|\bnet income\b|\bnet profit\b|"
    r"\bassets?\b|\bliabilities\b|\bequity\b|\bworking capital\b|\bnet debt\b|"
    r"\boperating (?:income|profit)\b",
    re.IGNORECASE,
)
_DOCUMENT_KEYWORDS = re.compile(
    r"stratégi\w*|risqu\w*|\brse\b|\besg\b|gouvernance|environnement|durabilit\w*|"
    r"cybersécurité|faits marquants|commentaire de gestion|politique|"
    r"rapport\w*|document\w*|expansion|international\w*|développement|implantation\w*|marché\w*|"
    r"power\s*card|innovation|recherche\s*(?:et|&)\s*d[ée]veloppement|\br\s*&\s*d\b|\bsaas\b|"
    r"\bstrategy\b|\brisk\w*\b|\besg\b|\bgovernance\b|\bsustainability\b",
    re.IGNORECASE,
)
# These are concrete financial objects. Generic words such as "croissance",
# "évolution" and "performance" are deliberately excluded: in
# "stratégie de croissance" they describe the documentary topic, not a KPI.
_FINANCIAL_CORE_KEYWORDS = re.compile(
    r"chiffre d.affaires|\bca\b|résultat|revenu|ebitda|\bebit\b|actifs?|dettes?|passif|"
    r"capitaux propres|ratio|marge|\broe\b|\broa\b|rentabilit\w*|cash.?flow|trésorerie|"
    r"dividende|\bper\b|\bp/e\b|\beps\b|\bbeta\b|\bnet debt\b|"
    r"indicateur\w*\s+financier|financial\s+(?:metric|indicator|performance)",
    re.IGNORECASE,
)
# Naming a chart TYPE ("camembert", "courbe") implies wanting a chart just as
# much as saying "graphique" itself — a real bug found live: "fais-moi un
# camembert de..." matched none of these words, so the question was routed to
# financial_analyst alone (no chart_tool wired there) and silently answered
# with plain numbers instead of ever generating the image.
_CHART_KEYWORDS = re.compile(
    r"graphique|graphe|diagramme|chart|visualis|camembert|courbe|histogramme|"
    r"\bbarres?\b|\bbar\b|\bpie\b|\baire\b|\barea\b|"
    r"\blines?\s+charts?\b|\bgraphiques?\s+en\s+lignes?\b|\bhorizontal\s+bar",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Mixed-question fast path: RunnableParallel + RunnableLambda.
#
# The full supervisor handles "chiffres ET risques" by running financial_analyst
# THEN document_analyst THEN a 3rd LLM call to rewrite both into a synthesis —
# all sequential. RunnableParallel invokes both specialists at once (same input
# broadcast to each branch, LangChain runs them on separate threads), and
# RunnableLambda replaces the "synthesis" LLM call with a plain Python merge:
# each specialist already returns chat-ready, sourced prose, so stitching them
# under two headings loses nothing and costs zero extra LLM tokens.
# --------------------------------------------------------------------------- #
def _merge_mixed(results):
    financial_msgs = results["financial"]["messages"]
    document_msgs = results["document"]["messages"]
    merged = (
        f"**Chiffres**\n{financial_msgs[-1].content}\n\n"
        f"**Contexte qualitatif**\n{document_msgs[-1].content}"
    )
    # Concatenate both branches' full message lists (duplicate human questions
    # are harmless here: views.py only reads the last message's content and
    # scans every message for tool_calls, so nothing downstream is confused by
    # the repeat) then append the merged text as the actual final answer.
    return {"messages": financial_msgs + document_msgs + [AIMessage(content=merged)]}


def _tag_for(domain_instruction):
    """Prefix the human question with a one-line steering instruction.

    A rule buried in the system prompt (among a dozen others) wasn't salient
    enough: tested twice, the Document Agent silently skipped calling
    document_context_tool on a mixed question and answered "I don't know" from
    bare reasoning instead. Prepending the instruction directly onto the human
    message — the freshest, most attended-to part of the prompt — fixed it
    reliably where the system-prompt rule alone did not.
    """
    def _tag(input_dict):
        messages = list(input_dict["messages"])
        last = messages[-1]
        content = last["content"] if isinstance(last, dict) else last.content
        messages[-1] = {"role": "user", "content": f"{domain_instruction}\n\nQuestion : {content}"}
        return {"messages": messages}
    return RunnableLambda(_tag)


_mixed_chain = None


def _mixed_fast_path():
    global _mixed_chain
    if _mixed_chain is None:
        _mixed_chain = (
            RunnableParallel(
                financial=_tag_for(
                    "Cette question a plusieurs volets ; occupe-toi UNIQUEMENT du volet "
                    "chiffré (un autre agent traite le reste). Utilise tes outils "
                    "immédiatement, ne demande pas confirmation."
                ) | _financial_agent(),
                document=_tag_for(
                    "Cette question a plusieurs volets ; occupe-toi UNIQUEMENT du volet "
                    "qualitatif — stratégie/risques/RSE (un autre agent traite le reste). "
                    "Appelle document_context_tool immédiatement, ne demande pas confirmation."
                ) | _document_agent(),
            )
            | RunnableLambda(_merge_mixed)
        )
    return _mixed_chain


def _mixed_deterministic_path(input_dict):
    """Run the numeric branch from validated rows and the qualitative branch once."""
    messages = list(input_dict["messages"])
    last = messages[-1]
    question = last["content"] if isinstance(last, dict) else last.content
    numeric = run_analysis_workflow(question, messages, allow_mixed=True)
    if not numeric:
        return None

    document_messages = list(messages)
    document_messages[-1] = {
        "role": "user",
        "content": (
            "Cette question comporte aussi un volet qualitatif. Traite uniquement "
            "la stratégie, les risques, la RSE ou les facteurs de gestion. Appelle "
            "document_context_tool immédiatement et cite les pages.\n\n"
            f"Question : {question}"
        ),
    }
    # A mixed request gets one retrieval + one synthesis round. The bounded
    # recursion prevents a small local model from repeatedly re-querying the
    # same qualitative tool and turning one chat message into a multi-minute run.
    # For a mixed turn, retrieval is already the auditable qualitative result.
    # Avoid a second open-ended ReAct loop: it added no new evidence in the
    # benchmark and could keep Ollama busy for minutes on risk questions.
    hits = t.document_context_tool(query=question, top_k=5)
    if hits:
        qualitative_lines = ["Passages qualitatifs récupérés dans les rapports :", ""]
        for hit in hits:
            source = hit.get("source") or "Rapport HPS"
            if hit.get("page"):
                source += f", p. {hit['page']}"
            text = " ".join((hit.get("text") or "").split())
            qualitative_lines.append(f"- **{source}** : {text}")
        qualitative_answer = "\n".join(qualitative_lines)
    else:
        qualitative_answer = "Aucun passage qualitatif pertinent n'a été retrouvé dans les rapports indexés."
    qualitative_messages = []
    qualitative_sources = [
        {
            "document_id": hit.get("document_id"), "page": hit.get("page"),
            "year": hit.get("year"), "source": hit.get("source"),
            "quote": hit.get("text", ""), "section": hit.get("section"),
            "rank": hit.get("rank"), "verified": False,
        }
        for hit in hits
        if hit.get("document_id") is not None and hit.get("page") is not None
    ]
    merged = (
        f"**Chiffres**\n{numeric['answer']}\n\n"
        f"**Contexte qualitatif**\n{qualitative_answer}"
    )
    return {
        "messages": messages + qualitative_messages + [AIMessage(content=merged)],
        "sources": numeric.get("sources", []) + qualitative_sources,
        "tools": numeric.get("tools", []),
    }


class SmartRouter:
    """Drop-in replacement for the supervisor with the same .invoke() contract."""

    def invoke(self, input_dict):
        last = input_dict["messages"][-1]
        question = last["content"] if isinstance(last, dict) else last.content

        wants_chart = bool(_CHART_KEYWORDS.search(question))
        is_financial = bool(_FINANCIAL_KEYWORDS.search(question))
        is_document = bool(_DOCUMENT_KEYWORDS.search(question))
        # A qualitative phrase such as "stratégie de croissance" must stay
        # documentary. Only a concrete KPI/financial object makes it mixed.
        if is_document and not _FINANCIAL_CORE_KEYWORDS.search(question):
            is_financial = False

        # Relationship questions need several independent pieces of evidence.
        # Plan them explicitly, execute their retrieval steps concurrently, and
        # use one final synthesis instead of asking a ReAct agent to improvise
        # the whole chain. Chart composition remains on the existing path.
        if should_use_multihop(question) or should_use_comparative_workflow(question):
            multi_hop = _run_relationship_workflow(question)
            if multi_hop:
                return {
                    "messages": list(input_dict["messages"]) + [AIMessage(content=multi_hop["answer"])],
                    "sources": multi_hop["sources"],
                    "tools": multi_hop["tools"],
                    "workflow": multi_hop["workflow"],
                    "series": multi_hop.get("series"),
                    "chart_choice_needed": multi_hop.get("chart_choice_needed", False),
                }

        # Remaining non-multi-hop charts need the full supervisor: chart_tool
        # isn't wired to either specialist, and the supervisor's
        # financial_analyst/document_analyst wrapper tools collapse each
        # specialist's answer down to plain text (`-> str`), which silently
        # drops the structured {document_id, page, quote} sources the
        # frontend's preview modal relies on (see views.py::_extract_sources).
        # Every other case — single-domain, mixed, or genuinely ambiguous
        # (e.g. a bare "oui traite ça" follow-up that matches neither keyword
        # set) — goes through a path that calls the specialists directly, so
        # sources always survive.
        if wants_chart:
            return build_supervisor().invoke(input_dict)
        if is_financial and not is_document:
            return _financial_agent().invoke(input_dict)
        if is_document and not is_financial:
            return _document_agent().invoke(input_dict)
        if not is_financial and not is_document:
            # Do not let a vague prompt trigger several expensive exploratory
            # tool calls. Ask for the missing analytical axis immediately.
            return {
                "messages": list(input_dict["messages"]) + [AIMessage(content=(
                    "Je peux analyser HPS sur plusieurs axes. Précisez l'indicateur "
                    "ou le sujet souhaité : chiffre d'affaires, rentabilité, dette, "
                    "bourse, stratégie ou risques, avec la période si nécessaire."
                ))]
            }
        if is_financial and is_document and not wants_chart:
            deterministic = _mixed_deterministic_path(input_dict)
            if deterministic:
                return deterministic
        return _mixed_fast_path().invoke(input_dict)


def build_smart_router():
    return SmartRouter()
