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
from documents.services.agent.prompt_registry import get_prompt
from documents.services.ollama_config import get_ollama_base_url

MODEL = "qwen3.5:9b"
OLLAMA_BASE_URL = get_ollama_base_url()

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


_PROMPT = ChatPromptTemplate.from_template(get_prompt("kpi_extraction"))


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
