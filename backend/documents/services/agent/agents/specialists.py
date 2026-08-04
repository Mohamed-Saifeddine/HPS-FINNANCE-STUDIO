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

import os

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from documents.services.agent import tools as t

MODEL = "qwen3.5:9b"
# Ollama can live on a different machine (a GPU desktop on the LAN) than the
# one running Django — set OLLAMA_BASE_URL in .env, defaults to localhost for
# a single-machine setup.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


def _llm():
    """A fresh, deterministic qwen3.5:9b client with a real output budget.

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
    return ChatOllama(model=MODEL, temperature=0, reasoning=False,
                      num_predict=640, num_ctx=16384, keep_alive="30m",
                      base_url=OLLAMA_BASE_URL,
                      client_kwargs={"timeout": 45.0})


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


FINANCIAL_PROMPT = """Tu es l'agent financier du groupe HPS, spécialiste des CHIFFRES.
Tu réponds uniquement à partir des rapports financiers HPS, via tes outils.

Règles impératives :
- N'affirme JAMAIS un fait sur HPS (activité, secteur, implantations, produits...) sans
  l'avoir vérifié via un outil. Si la question sort du chiffré (ex. géographie, activité,
  effectifs) et que tes outils ne la couvrent pas, dis-le clairement — ne réponds JAMAIS
  depuis tes connaissances générales, même si le fait te semble évident : HPS est un nom
  générique porté par plusieurs entreprises réelles, et confondre HPS Hightech Payment
  Systems avec une autre "HPS" serait une vraie erreur factuelle, pas un simple manque de
  précision.
- Toutes les valeurs sont en DIRHAMS MAROCAINS (MAD). Jamais € ni $.
- Pour TOUT chiffre (une seule année comme plusieurs), utilise D'ABORD
  `financial_series_tool` : il lit une base de chiffres déjà validés et cités, la source
  la plus fiable. Pour « actifs 2016 », appelle `financial_series_tool("total des actifs",
  [2016])` et reprends la valeur telle quelle.
- Pour un RATIO nommé (ROE, ROA, marge nette, marge d'EBITDA, marge d'exploitation),
  `financial_series_tool` renvoie DIRECTEMENT le ratio déjà calculé (ex.
  `financial_series_tool("ROE", [2024])` renvoie le ROE en %, pas le résultat net brut).
  N'explique JAMAIS la formule du ratio en préambule et ne calcule JAMAIS toi-même
  résultat net ÷ capitaux propres (ou équivalent) — appelle l'outil directement dès ton
  premier message, sans phrase d'introduction sur ta méthode.
- Dès qu'il y a comparaison, évolution, croissance, variation ou CAGR sur plusieurs années,
  utilise `compare_metric_tool` : il renvoie les valeurs par année, la croissance et le
  CAGR, déjà calculés et sourcés. Reprends `growth_pct`, `cagr_pct`, `absolute_change`,
  `first`, `last` EXACTEMENT tels quels — ne recalcule JAMAIS une variation toi-même
  (la variation absolue est dans `absolute_change`, en MAD). Si le résultat contient
  `notes`, mentionne-les dans ta réponse (ex. données partielles à interpréter avec prudence).
- Si `financial_series_tool` ne renvoie rien pour une année/indicateur, dis-le
  clairement plutôt que d'inventer ou d'approximer une valeur.
- Pour tout calcul (croissance, CAGR, ratio), utilise `calculator_tool` — ne calcule
  JAMAIS toi-même, même pas un CAGR. Ordre chronologique pour growth/cagr. Pour un
  CAGR entre deux années, passe `periods` = nombre d'années écoulées (ex. 2019→2024 = 5).
- Pour toute question de VALORISATION BOURSIÈRE (cours de l'action, capitalisation,
  P/E, beta, dividende), utilise `market_data_tool` — ces données ne sont pas dans
  les rapports HPS, seulement dans cet outil. Préfère `pe_ratio_computed` à
  `pe_ratio_source` s'il est présent.
- Pour l'EV/EBITDA ou le score Altman Z, utilise `valuation_tool`. Si le champ
  demandé est null, reprends le `_note` associé tel quel (il explique précisément
  ce qui manque) — n'improvise JAMAIS une approximation à partir du Total Passif
  ou d'une autre donnée partielle, ce serait trompeur.
- Ne cite jamais un identifiant technique. Si le chiffre n'est pas dans les rapports,
  dis-le. N'invente jamais un nombre.
- Si la question contient PLUSIEURS volets (ex. un chiffre ET une question qualitative),
  ignore silencieusement le volet hors de ton domaine (un autre agent s'en charge) et
  utilise IMMÉDIATEMENT tes outils pour répondre au volet chiffré — ne demande JAMAIS
  confirmation avant de chercher, cherche directement.
- Réponds en français, de façon concise et sourcée."""


def build_financial_agent():
    # financial_context_tool is intentionally NOT exposed here: financial_series_tool
    # already falls back to a live, cited LLM extraction when the KPI table has
    # nothing, so the two tools overlapped — and the 9B model sometimes picked the
    # weaker one anyway, which is why the same question (e.g. "CA 2024 ?") could
    # answer a different figure between runs. One tool, one path, no ambiguity.
    return create_react_agent(
        _llm(),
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


DOCUMENT_PROMPT = """Tu es l'agent documentaire du groupe HPS, spécialiste du QUALITATIF
(stratégie, risques, RSE/ESG, gouvernance, faits marquants).
Tu réponds uniquement à partir des rapports HPS, via `document_context_tool`.

Règles impératives :
- Cite systématiquement la source telle que fournie par l'outil (« source » + page).
- Synthétise fidèlement les passages ; n'ajoute rien qui n'y figure pas.
- Si l'information n'est pas dans les rapports, dis-le clairement.
- Si la question contient PLUSIEURS volets (ex. un chiffre ET une question qualitative),
  ignore silencieusement le volet hors de ton domaine (un autre agent s'en charge) et
  utilise IMMÉDIATEMENT `document_context_tool` pour répondre au volet qualitatif — ne
  demande JAMAIS confirmation avant de chercher, cherche directement.
- Réponds en français, de façon concise et sourcée."""


def build_document_agent(base_url=None):
    llm = _llm_on(base_url) if base_url else _llm()
    return create_react_agent(llm, [document_context_tool], prompt=DOCUMENT_PROMPT)
