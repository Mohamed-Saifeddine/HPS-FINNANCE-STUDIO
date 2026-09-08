"""Verify management statements against validated financial evidence.

This component is intentionally downstream from retrieval and evidence
verification. It never retrieves, calculates, or invents financial values; it
only maps documentary claims to facts already present in the shared Evidence
Pack and validates the model's evidence references before exposing a verdict.
"""

from __future__ import annotations

import json
import re
from typing import Any

from documents.services.agent.llm_gateway import LLMProviderError, chat
from documents.services.agent.prompt_registry import render_prompt


_CLAIM_SOURCE_RE = re.compile(
    r"\b(?:direction|management|dirigeants?|rapport|communiqu[ée]|pr[ée]sidence|"
    r"directeur|strat[ée]gie|objectifs?|guidance|discours|d[ée]clarations?|"
    r"affirmations?|commentaires?)\b",
    re.I,
)
_CLAIM_ACTION_RE = re.compile(
    r"\b(?:affirme|affirment|annonce|annoncent|indique|indiquent|d[ée]clare|"
    r"d[ée]clarent|estime|estiment|pr[ée]voit|pr[ée]voient|promet|promettent|"
    r"soutient|soutiennent|pr[ée]sente|pr[ée]sentent|avance|avancent)\b",
    re.I,
)
_VERIFICATION_RE = re.compile(
    r"\b(?:v[ée]rifie|v[ée]rifier|confirme|confirment|confirmation|coh[ée]rent|"
    r"coh[ée]rence|correspond|refl[èe]te|refl[èe]tent|soutenu|soutenue|soutiennent|"
    r"justifi[ée]|contredit|contredisent|confront\w*|compatible|"
    r"est.ce (?:vrai|exact)|preuves?)\b",
    re.I,
)
_EXPLICIT_RELATION_RE = re.compile(
    r"(?:discours|d[ée]claration|affirmation|commentaire|objectif|strat[ée]gie).{0,90}"
    r"(?:r[ée]sultat|chiffre|donn[ée]e|kpi|performance)|"
    r"(?:r[ée]sultat|chiffre|donn[ée]e|kpi|performance).{0,90}"
    r"(?:discours|d[ée]claration|affirmation|commentaire|objectif|strat[ée]gie)",
    re.I,
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
_ALLOWED_VERDICTS = {
    "confirmed",
    "partially_confirmed",
    "contradicted",
    "not_verifiable",
}
_AUGMENTED_ANALYSIS_RE = re.compile(
    r"^\s*(?:analyse|pr[ée]pare|r[ée]alise|produis|fais)\b.*\b(?:performance|"
    r"synth[èe]se|rapport|comit[ée]|plusieurs|global|approfondi)",
    re.I,
)
_FORWARD_OR_CAUSAL_RE = re.compile(
    r"devrait|devra|permettr|objectif|ambition|gr[aâ]ce [àa]|port[ée]e?\s+par|"
    r"en raison de|s['’]explique|attribu|strat[ée]gi|acquisition|international",
    re.I,
)
_METRIC_TEXT_PATTERNS = {
    "revenue": re.compile(r"chiffre d.affaires|revenu|ventes?", re.I),
    "net_income": re.compile(r"r[ée]sultat net|b[ée]n[ée]fice net", re.I),
    "ebitda": re.compile(r"\bebitda\b", re.I),
    "ebit": re.compile(r"\bebit\b|r[ée]sultat (?:d.exploitation|op[ée]rationnel)", re.I),
    "operating_margin": re.compile(r"marge (?:op[ée]rationnelle|d.exploitation)", re.I),
    "net_margin": re.compile(r"marge nette", re.I),
    "ebitda_margin": re.compile(r"marge (?:d.)?ebitda", re.I),
    "roe": re.compile(r"\broe\b|rentabilit[ée] des capitaux propres", re.I),
    "roa": re.compile(r"\broa\b|rentabilit[ée] des actifs", re.I),
    "cash_flow": re.compile(r"cash.?flow|flux de tr[ée]sorerie", re.I),
    "net_debt": re.compile(r"dette nette|endettement net", re.I),
}
_MEASURABLE_GROWTH_RE = re.compile(
    r"(?:croissance|activit[ée]).{0,55}(?:souten|progress|augment|hausse|fort|"
    r"acc[ée]l[èe]r|ralent|recul)|(?:souten|progress|augment|hausse|fort|"
    r"acc[ée]l[èe]r|ralent|recul).{0,55}(?:croissance|activit[ée])",
    re.I,
)
_GROWTH_PROFILE_RE = re.compile(
    r"(?:renforc|am[ée]lior|d[ée]velopp).{0,45}(?:profil|perspective|objectif)"
    r".{0,35}(?:croissance|profitabilit[ée])",
    re.I,
)
_TREND_CLAIM_RE = re.compile(
    r"(?:chiffre d.affaires|revenu|ventes?|r[ée]sultat|marge|ebitda|ebit|roe|roa|"
    r"cash.?flow|flux de tr[ée]sorerie|dette|endettement).{0,90}"
    r"(?:progress|augment|hausse|am[ée]lior|recul|baiss|diminu|ralent|stable|"
    r"d[ée]grad|atteint|s.[ée]tablit)|"
    r"(?:progress|augment|hausse|am[ée]lior|recul|baiss|diminu|ralent|stable|"
    r"d[ée]grad|atteint|s.[ée]tablit).{0,90}"
    r"(?:chiffre d.affaires|revenu|ventes?|r[ée]sultat|marge|ebitda|ebit|roe|roa|"
    r"cash.?flow|flux de tr[ée]sorerie|dette|endettement)",
    re.I,
)
_ACCOUNTING_POLICY_RE = re.compile(
    r"m[ée]thode (?:de |du )?(?:comptabilisation|b[ée]n[ée]fice)|"
    r"(?:est|sont) comptabilis[ée]s?|reconna[iî]tre en chiffre d.affaires|"
    r"degr[ée] d.avancement|norme comptable|principes? comptables?",
    re.I,
)
_VERDICT_LABELS = {
    "confirmed": "Confirmée",
    "partially_confirmed": "Partiellement confirmée",
    "contradicted": "Contredite",
    "not_verifiable": "Non vérifiable",
}


def management_claim_intent(question: str) -> dict[str, Any]:
    """Return an auditable, deterministic routing decision."""
    normalized = " ".join((question or "").split())
    has_source = bool(_CLAIM_SOURCE_RE.search(normalized))
    has_action = bool(_CLAIM_ACTION_RE.search(normalized))
    has_verification = bool(_VERIFICATION_RE.search(normalized))
    explicit_relation = bool(_EXPLICIT_RELATION_RE.search(normalized))
    has_causal_claim = bool(_FORWARD_OR_CAUSAL_RE.search(normalized))
    required = has_verification and (
        explicit_relation or (has_source and (has_action or has_causal_claim))
    )
    reasons = []
    if has_source:
        reasons.append("management_or_claim_source")
    if has_action:
        reasons.append("claim_action")
    if has_verification:
        reasons.append("verification_request")
    if explicit_relation:
        reasons.append("claim_to_results_relation")
    if has_causal_claim:
        reasons.append("causal_or_forward_claim")
    return {
        "required": required,
        "augment_existing_analysis": bool(_AUGMENTED_ANALYSIS_RE.search(normalized)),
        "score": sum((
            has_source, has_action, has_verification, explicit_relation,
            has_causal_claim,
        )),
        "reasons": reasons,
    }


def should_verify_management_claim(question: str) -> bool:
    return bool(management_claim_intent(question)["required"])


def _source_reference(source: dict[str, Any]) -> str | None:
    document = source.get("document") or source.get("source")
    page = source.get("page")
    if not document:
        return None
    return f"{document}, page {page}" if page else str(document)


def _statement_metrics(text: str) -> set[str]:
    metrics = {
        metric for metric, pattern in _METRIC_TEXT_PATTERNS.items()
        if pattern.search(text or "")
    }
    if _MEASURABLE_GROWTH_RE.search(text or "") or _GROWTH_PROFILE_RE.search(text or ""):
        metrics.add("revenue")
    return metrics


def _statement_is_measurable(text: str) -> bool:
    if not _statement_metrics(text) or _ACCOUNTING_POLICY_RE.search(text or ""):
        return False
    return bool(
        _CLAIM_ACTION_RE.search(text or "")
        or _TREND_CLAIM_RE.search(text or "")
        or _MEASURABLE_GROWTH_RE.search(text or "")
        or _GROWTH_PROFILE_RE.search(text or "")
        or _FORWARD_OR_CAUSAL_RE.search(text or "")
    )


def build_management_claim_brief(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Expose only validated facts and traceable documentary statements."""
    requested_metrics = _statement_metrics(question)
    facts = []
    for fact in evidence_pack.get("facts") or []:
        if not fact.get("usable"):
            continue
        facts.append({
            "id": fact.get("id"),
            "subject": fact.get("subject"),
            "fiscal_year": fact.get("fiscal_year"),
            "scope": fact.get("scope"),
            "value": fact.get("value"),
            "unit": fact.get("unit"),
            "currency": fact.get("currency"),
            "sources": [
                {
                    "reference": _source_reference(source),
                    "quote": source.get("quote") or "",
                    "status": source.get("evidence_status"),
                }
                for source in fact.get("sources") or []
                if source.get("evidence_status") != "rejected"
            ],
        })

    statements = []
    for item in evidence_pack.get("qualitative_evidence") or []:
        text = " ".join(str(item.get("text") or "").split())
        if not text:
            continue
        # Retrieval can return passages near the requested theme without an
        # actual measurable management claim (for example governance text
        # containing the word "croissance"). Such context remains in the
        # Evidence Pack for audit, but must not become a verified claim.
        if not _statement_is_measurable(text):
            continue
        if requested_metrics and not (requested_metrics & _statement_metrics(text)):
            continue
        statements.append({
            "id": item.get("id"),
            "domain": item.get("domain"),
            "subject": item.get("subject"),
            "statement": text,
            "sources": [
                {
                    "reference": _source_reference(source),
                    "quote": source.get("quote") or text,
                    "status": source.get("evidence_status"),
                }
                for source in item.get("sources") or []
                if source.get("evidence_status") != "rejected"
            ],
        })
    return {
        "version": "1.0",
        "question": " ".join((question or "").split()),
        "routing": management_claim_intent(question),
        "management_statements": statements,
        "validated_financial_facts": facts,
        "evidence_status": (verification or {}).get("status"),
        "missing_requirements": (verification or {}).get("missing_requirements") or {},
        "conflicts": evidence_pack.get("conflicts") or [],
    }


def _parse_json(content: str) -> dict[str, Any]:
    return json.loads(_JSON_FENCE_RE.sub("", (content or "").strip()))


def _validated_result(raw: dict[str, Any], brief: dict[str, Any]) -> dict[str, Any]:
    known_claims = {
        item.get("id"): item for item in brief.get("management_statements") or []
        if item.get("id")
    }
    known_facts = {
        item.get("id"): item for item in brief.get("validated_financial_facts") or []
        if item.get("id")
    }
    claims = []
    for candidate in raw.get("claims") or []:
        claim_id = candidate.get("claim_evidence_id")
        fact_ids = list(dict.fromkeys(candidate.get("financial_fact_ids") or []))
        valid_fact_ids = [fact_id for fact_id in fact_ids if fact_id in known_facts]
        claim = known_claims.get(claim_id)
        claim_metrics = _statement_metrics((claim or {}).get("statement") or "")
        fact_metrics = {
            known_facts[fact_id].get("subject") for fact_id in valid_fact_ids
        }
        comparable = bool(claim_metrics & fact_metrics)
        verdict = candidate.get("verdict")
        if verdict not in _ALLOWED_VERDICTS:
            verdict = "not_verifiable"
        if claim is None or not valid_fact_ids or not comparable:
            verdict = "not_verifiable"
        elif verdict == "confirmed" and _FORWARD_OR_CAUSAL_RE.search(claim["statement"]):
            # A matching trend can support the measurable direction, but it
            # cannot prove a strategic cause, ambition, or forward-looking
            # promise on its own.
            verdict = "partially_confirmed"
        confidence = candidate.get("confidence")
        try:
            confidence = max(0.0, min(float(confidence), 1.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if verdict == "not_verifiable":
            confidence = min(confidence, 0.49)
        claims.append({
            "claim_evidence_id": claim_id if claim else None,
            "claim": (claim or {}).get("statement") or candidate.get("claim") or "Affirmation non identifiée",
            "financial_fact_ids": valid_fact_ids,
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "explanation": " ".join(str(candidate.get("explanation") or "").split()),
            "claim_sources": (claim or {}).get("sources") or [],
            "financial_facts": [known_facts[fact_id] for fact_id in valid_fact_ids],
        })
    if not claims:
        claims = [{
            "claim_evidence_id": None,
            "claim": "Aucune affirmation précise et traçable n'a été isolée.",
            "financial_fact_ids": [],
            "verdict": "not_verifiable",
            "confidence": 0.0,
            "explanation": "Les preuves disponibles ne permettent pas une confrontation fiable.",
            "claim_sources": [],
            "financial_facts": [],
        }]
    verdicts = {claim["verdict"] for claim in claims}
    overall = next(iter(verdicts)) if len(verdicts) == 1 else "mixed"
    return {"status": "complete", "overall_verdict": overall, "claims": claims}


def _render_answer(result: dict[str, Any]) -> str:
    claims = result.get("claims") or []
    lines = ["**Vérification des affirmations du management**", ""]
    for index, claim in enumerate(claims, start=1):
        label = _VERDICT_LABELS.get(claim.get("verdict"), "Résultats mixtes")
        lines.append(f"**Affirmation {index} — {label}**")
        lines.append(claim.get("claim") or "Affirmation non identifiée")
        if claim.get("explanation"):
            lines.append(claim["explanation"])
        references = []
        for source in claim.get("claim_sources") or []:
            if source.get("reference"):
                references.append(source["reference"])
        for fact in claim.get("financial_facts") or []:
            references.extend(
                source["reference"] for source in fact.get("sources") or []
                if source.get("reference")
            )
        references = list(dict.fromkeys(references))
        if references:
            lines.append("Preuves : " + "; ".join(f"**{item}**" for item in references) + ".")
        lines.append(f"Confiance : {round(float(claim.get('confidence', 0)) * 100)} %.")
        lines.append("")
    lines.append(
        "Le verdict mesure la cohérence avec les preuves disponibles; il ne constitue "
        "ni une appréciation de l'intention de la direction ni une preuve de causalité."
    )
    return "\n".join(lines)


def generate_management_claim_verification(
    question: str,
    evidence_pack: dict[str, Any],
    verification: dict[str, Any] | None = None,
    *,
    llm_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate and validate a claim-to-fact comparison."""
    brief = build_management_claim_brief(question, evidence_pack, verification)
    fallback = _validated_result({}, brief)
    if not brief["management_statements"] or not brief["validated_financial_facts"]:
        fallback["answer"] = _render_answer(fallback)
        fallback.update({"brief": brief, "mode": "deterministic_insufficient"})
        return fallback
    prompt = render_prompt(
        "management_claim_verification",
        VERIFICATION_BRIEF=json.dumps(brief, ensure_ascii=False),
    )
    try:
        call = chat(
            [{"role": "user", "content": prompt}],
            purpose="claim_verification",
            max_tokens=900,
            temperature=0,
            json_mode=True,
        )
        if llm_trace is not None:
            llm_trace.append(call.trace())
        result = _validated_result(_parse_json(call.content), brief)
        result.update({"brief": brief, "mode": "llm_structured"})
    except (LLMProviderError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        result = fallback
        result.update({"brief": brief, "mode": "deterministic_fallback"})
    result["answer"] = _render_answer(result)
    return result
