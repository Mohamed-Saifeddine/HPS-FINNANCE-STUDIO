"""Clean KPI extraction — Pydantic contract + LCEL chain + deterministic validation.

The production path for financial figures. Instead of on-the-fly noisy extraction,
this builds a validated KPI series ONCE, offline:
  1. Target the consolidated financial-statement chunks (v2 metadata) of a report.
  2. An LCEL chain (prompt | qwen3.5-json | Pydantic parser) proposes structured KPIs.
  3. Deterministic validation (citation<->value, plausibility) accepts or rejects each.
Accepted KPIs are written to FinancialMetric with method='llm' and a scope + quote.
"""

import json
import os
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError
from typing import Literal, Optional

MODEL = "qwen3.5:9b"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

CANONICAL_METRICS = ["revenue", "net_income", "ebitda", "ebit", "depreciation_amortization",
                     "assets", "liabilities", "equity", "cash_flow"]

# Plausibility band for absolute MAD totals (reused from the tools guardrail).
ABS_MIN, ABS_MAX = 10_000_000, 100_000_000_000


class ExtractedKPI(BaseModel):
    metric: Literal["revenue", "net_income", "ebitda", "ebit", "depreciation_amortization",
                    "assets", "liabilities", "equity", "cash_flow"]
    value: float
    scope: Literal["consolidated", "parent", "unknown"]
    quote: str
    page: Optional[int] = None


class KPIExtraction(BaseModel):
    kpis: list[ExtractedKPI]


_PROMPT = ChatPromptTemplate.from_template(
    """Tu es un analyste financier. Voici des extraits des états financiers de HPS pour l'exercice {year} :

{context}

Extrais UNIQUEMENT les indicateurs financiers présents et certains, pour l'exercice {year}.
Privilégie STRICTEMENT les valeurs CONSOLIDÉES (groupe) quand elles existent.

Contraintes STRICTES :
- metric ∈ {metrics} (utilise exactement ces clés anglaises).
- value : nombre entier en MAD, sans espaces ni symboles.
- scope : "consolidated" ou "parent" (jamais autre chose).
- quote : la phrase/ligne EXACTE des extraits qui contient littéralement ce nombre.
- N'invente rien. Si un indicateur n'est pas clairement présent, ne l'inclus pas.
- ATTENTION pour "liabilities" : "Total Passif" désigne le total du bilan (Passif =
  Capitaux propres + Dettes), donc il est numériquement ÉGAL à "Total Actif" — ce N'EST
  PAS "liabilities". N'extrais "liabilities" QUE depuis une ligne qui exclut explicitement
  les capitaux propres : "Total des dettes", "Dettes totales", "Dettes financières",
  "Passif exigible". Si seul "Total Passif" est présent et qu'aucune ligne de dettes
  distincte n'apparaît, N'INCLUS PAS "liabilities" pour cet exercice.
- DEUXIÈME PIÈGE pour "liabilities" (confusion réelle observée) : "Réserves consolidées"
  est une ligne des CAPITAUX PROPRES (dans le détail du poste "Capitaux propres" du bilan
  Passif), PAS une dette. Ne confonds JAMAIS "Réserves consolidées" avec "liabilities"
  même si elle apparaît juste au-dessus ou en dessous d'une vraie ligne de dettes dans le
  tableau — vérifie que le libellé exact de la ligne contient bien "dette"/"emprunt", pas
  "réserve"/"capitaux propres"/"résultat".
- ATTENTION pour "ebitda" : chez HPS, l'EBITDA n'apparaît PAS dans le compte de résultat
  mais dans les commentaires de gestion / faits marquants — cherche des formulations comme
  "EBITDA de X MMAD", "EBITDA MAD Xm", "EBITDA normalisé de X", "reported EBITDA", parfois
  en anglais mélangé au français. Prends la valeur consolidée du groupe pour l'exercice
  {year} exact (pas une variation en %, la valeur absolue en MAD). Cette valeur n'est
  disponible que pour certains exercices récents — c'est normal si tu ne la trouves pas.
- "ebit" = ligne "Résultat d'exploitation" / "Operating profit" du compte de résultat
  (PAS "Résultat courant", ni "Résultat net").
- "depreciation_amortization" = ligne "Dotations d'exploitation" / "Dotations aux
  amortissements" du compte de résultat (charge, prends la valeur en positif). Ces deux
  dernières lignes sont dans le tableau structuré du compte de résultat, contrairement à
  l'EBITDA — privilégie-les, elles permettent de recalculer l'EBITDA de façon fiable
  (EBITDA = Résultat d'exploitation + Dotations d'exploitation) même les années où
  l'EBITDA n'est pas communiqué explicitement.

Réponds UNIQUEMENT en JSON strict :
{{"kpis": [{{"metric": "...", "value": 123, "scope": "consolidated", "quote": "...", "page": 12}}]}}"""
)


def _parse(message):
    """Strip markdown fences and validate against the Pydantic contract."""
    text = message.content if hasattr(message, "content") else str(message)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
        return KPIExtraction.model_validate(data)
    except (json.JSONDecodeError, ValidationError):
        return KPIExtraction(kpis=[])


def build_chain():
    """LCEL chain: prompt | qwen3.5(json) | Pydantic-validated output."""
    llm = ChatOllama(model=MODEL, temperature=0, format="json", reasoning=False, num_predict=1024,
                     base_url=OLLAMA_BASE_URL)
    return _PROMPT | llm | RunnableLambda(_parse)


def quote_confirms_value(value, quote):
    """True if `quote` literally contains the digits of `value`.

    Two accepted spellings, because financial tables use both:
      1. The raw absolute figure, e.g. "99,934,967" for 99934967.
      2. "Key figures" tables in MMAD with one decimal, e.g. "246.6" for
         246600000 — found via a real bug: qwen3.5 correctly scales "246.6
         MMAD" to the full 246600000 integer, but the *unscaled* digit
         check then rejected it because "246600000" never literally appears
         in "246.6" — silently discarding a correct EBITDA extraction (and,
         by the same mechanism, any metric a report states in this format).
    """
    quote_digits = "".join(ch for ch in quote if ch.isdigit())
    if str(int(value)) in quote_digits:
        return True
    millions_digits = f"{value / 1e6:.1f}".replace(".", "").lstrip("-")
    return len(millions_digits) >= 3 and millions_digits in quote_digits


def is_valid_kpi(kpi):
    """Deterministic gate: value must be plausible AND appear in its own quote."""
    if not (ABS_MIN <= abs(kpi.value) <= ABS_MAX):
        return False
    return quote_confirms_value(kpi.value, kpi.quote)
