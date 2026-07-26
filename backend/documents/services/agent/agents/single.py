"""Single-agent financial analyst (Phase 6a).

One qwen3.5:9b model driving a ReAct loop over the four tools. This is the
simple, reliable baseline; the supervisor multi-agent version (Phase 6b) builds
on the same tools. Numbers are sourced primarily through the retriever (cited,
auditable passages); kpi_tool is a fast secondary hint for recent clean years.

Every run is journaled into AgentInteraction / ToolCall for auditability.
"""

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from documents.services.agent import tools as t

MODEL = "qwen3.5:9b"

SYSTEM_PROMPT = """Tu es un analyste financier expert du groupe HPS.
Tu réponds à partir des rapports financiers HPS uniquement, via tes outils.

Règles impératives :
- Toutes les valeurs financières de HPS sont exprimées en DIRHAMS MAROCAINS (MAD),
  jamais en euros ni en dollars. N'utilise jamais le symbole €.
- Pour TOUTE donnée chiffrée (chiffre d'affaires, résultat, etc.), utilise
  `retriever_tool` pour retrouver le passage exact du rapport contenant le chiffre,
  et CITE systématiquement la source telle qu'elle est fournie par l'outil (champ
  "source" + page), par exemple « Rapport Annuel 2024, p.96 ».
- Ne cite JAMAIS un identifiant technique (document ID) ; utilise le champ "source".
- RECOPIE les chiffres EXACTEMENT tels qu'ils apparaissent dans le passage. Ne les
  arrondis jamais, ne les modifie jamais, ne les ré-écris pas de mémoire.
- Pour tout calcul (croissance, ratio, CAGR), utilise `calculator_tool` — ne
  calcule jamais toi-même. Pour 'growth' et 'cagr', passe TOUJOURS les valeurs
  dans l'ordre chronologique : [valeur_année_ancienne, valeur_année_récente].
  Utilise le résultat du calculateur tel quel, ne le corrige pas à la main.
- Pour un graphique, utilise `chart_tool`.
- Si l'information n'est pas dans les rapports, dis-le clairement. N'invente rien.
- Réponds en français, de façon concise et sourcée."""


# --- Tool wrappers: expose our plain functions as LangChain tools -------------
@tool
def retriever_tool(query: str, years: list[int] = None, language: str = None) -> list:
    """Recherche des passages pertinents dans les rapports HPS pour une question.
    Utilise pour les questions qualitatives (stratégie, risques, commentaires) ET
    pour retrouver un chiffre exact avec sa source. years/language filtrent."""
    return t.retriever_tool(query=query, years=years, language=language, top_k=5)


@tool
def kpi_tool(metric_name: str, years: list[int] = None) -> list:
    """Récupère un indicateur financier structuré (raccourci, années récentes).
    metric_name: revenue, net_income, ebitda, ebit, assets, liabilities, equity,
    cash_flow, roe, roa, operating_margin."""
    return t.kpi_tool(metric_name=metric_name, years=years)


@tool
def calculator_tool(operation: str, values: list[float]) -> dict:
    """Calcul déterministe sur des valeurs. operation: growth, cagr, ratio, sum, avg."""
    return t.calculator_tool(operation=operation, values=values)


@tool
def chart_tool(chart_type: str, labels: list, values: list[float], title: str = "", ylabel: str = "") -> dict:
    """Génère un graphique (chart_type: 'bar' ou 'line') et renvoie le chemin du PNG."""
    return t.chart_tool(chart_type=chart_type, labels=labels, values=values, title=title, ylabel=ylabel)


# kpi_tool is intentionally NOT exposed to the agent: the heuristic KPI store
# proved unreliable (inconsistent/duplicate figures per year). Numbers come from
# retriever_tool instead — real, cited, user-verifiable passages. kpi_tool remains
# available in tools.py as a possible future shortcut once extraction is improved.
ALL_TOOLS = [retriever_tool, calculator_tool, chart_tool]


def build_agent():
    """Create the ReAct agent graph bound to qwen3.5:9b and the four tools."""
    # num_predict: give the model a real output budget so the final answer isn't
    # truncated; num_ctx: enough context for several structured-table chunks;
    # keep_alive: stay resident in Ollama between calls (avoids an ~8s reload).
    llm = ChatOllama(model=MODEL, temperature=0, reasoning=False,
                     num_predict=1024, num_ctx=16384, keep_alive="30m")
    return create_react_agent(llm, ALL_TOOLS, prompt=SYSTEM_PROMPT)
