"""Specialist sub-agents for the supervisor multi-agent (Phase 6b).

Each specialist is a small ReAct agent (qwen3.5:9b) with a focused toolset and a
narrow system prompt. Keeping each agent's job small is what makes the 9B model
reliable: the Financial Agent never has to reason about ESG prose, and the Document
Agent never touches a number.

The tool routing is driven by the benchmark evaluation:
  - Financial figures  -> the advanced retriever (fusion + rerank + MMR) targeted at
    the financial-statement sections wins decisively on quantitative precision.
  - Qualitative topics -> the plain hybrid retriever is better (advanced over-fuses
    across years and loses the right report), so the Document Agent uses it.
"""

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from documents.services.agent import tools as t
from documents.services.agent.llm_gateway import build_agent_model
from documents.services.agent.prompt_registry import get_prompt
from documents.services.ollama_config import get_ollama_base_url

MODEL = "qwen3.5:9b"
# All specialists use the remote Ollama server configured in backend/.env.
# OLLAMA_REMOTE_ONLY prevents an accidental fallback to this Mac.
OLLAMA_BASE_URL = get_ollama_base_url()


def _llm(provider=None):
    """A fresh tool-calling model with a bounded output budget.

    keep_alive keeps the model resident in Ollama between calls: without it the
    default 5-minute idle timeout evicts a 6GB model, and the ~8s reload cost
    lands on whichever request happens to arrive after a quiet spell (or, worse,
    mid-conversation, since the supervisor/specialist hops in a single request
    are themselves several seconds apart).

    num_predict=640 (was 1024): trimmed to push the mixed-question fast path
    (two specialists in parallel, see supervisor.py::_mixed_fast_path) under
    ~20s — the long tail was verbose specialist answers (e.g. an 11-bullet RSE
    list) eating the full 1024-token budget. 640 still comfortably fits a
    sourced figure or a several-paragraph qualitative answer; only the most
    exhaustive listings get trimmed.
    """
    return build_agent_model(max_tokens=640, provider=provider)


def _llm_on(base_url):
    """Same client as _llm(), pointed at a different Ollama instance.

    EXPERIMENTAL — see supervisor.py mixed-path comment. Ollama's desktop app
    serves each model with a single parallel slot (-np 1), so two specialists
    sharing one instance queue behind each other. A second `ollama serve`
    process (different port, its own model load) can run concurrently with
    the first at the OS level, at the cost of ~6-7GB more RAM and slower
    per-request throughput from CPU/GPU contention."""
    return ChatOllama(model=MODEL, temperature=0, reasoning=False,
                      num_predict=640, num_ctx=16384, keep_alive="30m",
                      base_url=base_url, client_kwargs={"timeout": 45.0})


# --------------------------------------------------------------------------- #
# Financial Agent — everything numeric (figures, series, growth, ratios)
# --------------------------------------------------------------------------- #
@tool
def financial_series_tool(metric_description: str, years: list[int]) -> list:
    """Récupère UNE valeur fiable par année pour un indicateur financier décrit.
    C'est le chemin FIABLE pour toute comparaison multi-années : il décompose année
    par année et vérifie que le chiffre apparaît dans sa citation.
    metric_description : langage naturel, ex. « chiffre d'affaires consolidé du groupe ».
    years : liste d'années, ex. [2020, 2024]."""
    return t.financial_series_tool(metric_description=metric_description, years=years)


@tool
def compare_metric_tool(metric_description: str, years: list[int]) -> dict:
    """Comparaison multi-années CLÉ EN MAIN pour un indicateur : récupère une valeur
    fiable par année PUIS calcule la croissance totale et le CAGR de façon déterministe.
    À utiliser pour TOUTE question d'évolution, croissance, variation, CAGR ou comparaison
    sur plusieurs années — un SEUL appel suffit, tout est déjà calculé et sourcé.
    metric_description : ex. « chiffre d'affaires consolidé ». years : ex. [2019, 2024].
    Renvoie {series, first, last, growth_pct, cagr_pct, periods_years}."""
    return t.compare_metric_tool(metric_description=metric_description, years=years)


@tool
def calculator_tool(operation: str, values: list[float], periods: int = None) -> dict:
    """Calcul déterministe. operation : growth, cagr, ratio, sum, avg.
    Pour 'growth'/'cagr', passe TOUJOURS les valeurs dans l'ordre chronologique
    [valeur_ancienne, ..., valeur_récente]. Pour 'cagr' avec seulement la première et
    la dernière valeur, passe `periods` = nombre d'ANNÉES écoulées (ex. 2019→2024 = 5).
    Utilise le résultat tel quel."""
    return t.calculator_tool(operation=operation, values=values, periods=periods)


@tool
def market_data_tool() -> dict:
    """Donnée de MARCHÉ BOURSIER de HPS : cours de l'action, capitalisation
    boursière, P/E, beta, rendement du dividende, range 52 semaines.
    À utiliser pour TOUTE question de valorisation boursière (P/E, capi,
    cours de l'action, dividende, beta) — ces données ne sont PAS dans les
    rapports financiers HPS, uniquement ici. Renvoie aussi `pe_ratio_computed`
    (recalculé avec notre propre résultat net déjà vérifié) à préférer à
    `pe_ratio_source` en cas de question précise sur le P/E."""
    return t.market_data_tool()


@tool
def valuation_tool() -> dict:
    """EV/EBITDA et score Altman Z de HPS. Utilise cet outil pour TOUTE
    question sur l'EV/EBITDA ou le risque de défaut/Altman Z — ne les calcule
    JAMAIS toi-même. Si `altman_z` est null, `altman_z_note` explique
    PRÉCISÉMENT quel indicateur manque : reprends cette explication telle
    quelle plutôt que de dire juste "indisponible"."""
    return t.valuation_tool()


FINANCIAL_PROMPT = get_prompt("financial_agent")


def build_financial_agent(provider=None):
    # financial_context_tool is intentionally NOT exposed here: financial_series_tool
    # already falls back to a live, cited LLM extraction when the KPI table has
    # nothing, so the two tools overlapped — and the 9B model sometimes picked the
    # weaker one anyway, which is why the same question (e.g. "CA 2024 ?") could
    # answer a different figure between runs. One tool, one path, no ambiguity.
    return create_react_agent(
        _llm(provider=provider),
        [compare_metric_tool, financial_series_tool, calculator_tool,
         market_data_tool, valuation_tool],
        prompt=FINANCIAL_PROMPT,
    )


# --------------------------------------------------------------------------- #
# Document Agent — qualitative / narrative (strategy, risk, ESG, governance)
# --------------------------------------------------------------------------- #
@tool
def document_context_tool(query: str, years: list[int] = None, language: str = None) -> list:
    """Recherche des passages qualitatifs dans les rapports HPS (stratégie, risques,
    RSE/ESG, gouvernance, commentaires de gestion). Retriever hybride, toutes sections.
    years/language filtrent. Renvoie des passages {text, source, year, page}."""
    return t.document_context_tool(query=query, years=years, language=language, top_k=5)


DOCUMENT_PROMPT = get_prompt("document_agent")


def build_document_agent(base_url=None, provider=None):
    llm = _llm_on(base_url) if base_url else _llm(provider=provider)
    return create_react_agent(llm, [document_context_tool], prompt=DOCUMENT_PROMPT)
