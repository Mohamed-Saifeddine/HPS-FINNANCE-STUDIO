"""Versioned prompt loading for the active agent workflows.

Prompt text lives in Markdown so instructions can evolve independently from the
Python orchestration. Selection stays deterministic: no LLM is spent choosing a
prompt, and an unknown/missing prompt fails before a model call.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


PROMPTS_ROOT = Path(__file__).with_name("prompts")

_PROMPTS = {
    ("financial_agent", "v1"): "financial/agent_v1.md",
    ("document_agent", "v1"): "documentary/agent_v1.md",
    ("supervisor", "v1"): "supervisor/agent_v1.md",
    ("multi_hop_planner", "v1"): "multi_hop/planner_v1.md",
    ("multi_hop_synthesis", "v1"): "multi_hop/synthesis_v1.md",
    ("financial_commentary", "v1"): "commentary/engine_v1.md",
    ("executive_summary", "v1"): "executive_summary/engine_v1.md",
    ("management_claim_verification", "v1"): "management_claim/engine_v1.md",
    ("narrative_consistency", "v1"): "narrative_consistency/engine_v1.md",
    ("outlook_verification", "v1"): "outlook_verification/engine_v1.md",
    ("financial_report_generator", "v1"): "report_generator/report_v1.md",
    ("financial_report_revision", "v1"): "report_generator/revision_v1.md",
    ("kpi_extraction", "v1"): "extraction/kpi_v1.md",
    ("figure_extraction", "v1"): "extraction/figure_v1.md",
    ("vision_metric_extraction", "v1"): "extraction/vision_metric_v1.md",
    ("vision_assets_extraction", "v1"): "extraction/vision_assets_v1.md",
    ("retrieval_query_variants", "v1"): "retrieval/query_variants_v1.md",
}
_PLACEHOLDER_RE = re.compile(r"<<([A-Z][A-Z0-9_]*)>>")


@lru_cache(maxsize=None)
def get_prompt(prompt_id: str, version: str = "v1") -> str:
    """Load one registered prompt and reject missing or empty prompt files."""
    relative_path = _PROMPTS.get((prompt_id, version))
    if relative_path is None:
        raise KeyError(f"Unknown prompt: {prompt_id}@{version}")
    path = (PROMPTS_ROOT / relative_path).resolve()
    if PROMPTS_ROOT.resolve() not in path.parents:
        raise ValueError(f"Prompt path escapes the prompt library: {relative_path}")
    try:
        content = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise RuntimeError(f"Registered prompt file is missing: {relative_path}") from exc
    if not content:
        raise RuntimeError(f"Registered prompt is empty: {relative_path}")
    return content


def render_prompt(prompt_id: str, version: str = "v1", **context: Any) -> str:
    """Render explicit ``<<NAME>>`` placeholders with strict missing-key checks."""
    template = get_prompt(prompt_id, version)
    required = set(_PLACEHOLDER_RE.findall(template))
    missing = sorted(required.difference(context))
    if missing:
        raise KeyError(
            f"Missing context for {prompt_id}@{version}: {', '.join(missing)}"
        )
    rendered = _PLACEHOLDER_RE.sub(lambda match: str(context[match.group(1)]), template)
    return rendered.strip()


def prompt_metadata(prompt_id: str, version: str = "v1") -> dict[str, str]:
    """Return stable metadata suitable for interaction traces and benchmarks."""
    content = get_prompt(prompt_id, version)
    return {
        "prompt_id": prompt_id,
        "prompt_version": version,
        "prompt_hash": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
    }
