"""Deterministic validation for plans proposed by the multi-hop LLM."""

from typing import Any

from documents.services.agent.analysis_workflow import METRIC_DESCRIPTIONS


ALLOWED_STEP_KINDS = {"document_search", "financial_series", "market_snapshot", "valuation"}


class PlanValidator:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def validate(self, plan: dict | None, requirements: dict[str, Any]) -> dict[str, Any]:
        plan = plan if isinstance(plan, dict) else {}
        issues = []
        steps = []
        seen_ids = set()
        seen_signatures = set()
        requested_metrics = set(requirements.get("metrics", []))
        requested_years = requirements.get("years", [])

        for index, candidate in enumerate(plan.get("steps") or []):
            if not isinstance(candidate, dict):
                issues.append("invalid_step")
                continue
            kind = candidate.get("kind")
            if kind not in ALLOWED_STEP_KINDS:
                issues.append(f"unsupported_kind:{kind}")
                continue

            step = {"id": str(candidate.get("id") or f"step_{index + 1}"), "kind": kind}
            if step["id"] in seen_ids:
                issues.append(f"duplicate_id:{step['id']}")
                step["id"] = f"step_{index + 1}"
            seen_ids.add(step["id"])

            if kind == "financial_series":
                metric = candidate.get("metric")
                if metric not in METRIC_DESCRIPTIONS or metric not in requested_metrics:
                    issues.append(f"unrequested_metric:{metric}")
                    continue
                step["metric"] = metric
                step["years"] = requested_years or self._valid_years(candidate.get("years"))
                signature = (kind, metric, tuple(step["years"]))
            elif kind == "document_search":
                query = " ".join(str(candidate.get("query") or "").split())
                if len(query) < 8:
                    issues.append("invalid_document_query")
                    continue
                step["query"] = query
                step["years"] = requested_years or self._valid_years(candidate.get("years"))
                signature = (kind, query.lower(), tuple(step["years"]))
            elif kind == "market_snapshot":
                if not requirements.get("requires_market_data"):
                    issues.append("unrequested_market_snapshot")
                    continue
                signature = (kind,)
            else:
                if not requirements.get("requires_valuation"):
                    issues.append("unrequested_valuation")
                    continue
                signature = (kind,)

            if signature in seen_signatures:
                issues.append(f"duplicate_step:{kind}")
                continue
            seen_signatures.add(signature)
            steps.append(step)

        present_metrics = {
            step["metric"] for step in steps if step["kind"] == "financial_series"
        }
        missing_metrics = [
            metric for metric in requirements.get("metrics", []) if metric not in present_metrics
        ]
        if missing_metrics:
            issues.extend(f"missing_metric:{metric}" for metric in missing_metrics)
        if requirements.get("requires_market_data") and not any(
            step["kind"] == "market_snapshot" for step in steps
        ):
            issues.append("missing_market_snapshot")
        if requirements.get("requires_valuation") and not any(
            step["kind"] == "valuation" for step in steps
        ):
            issues.append("missing_valuation")
        if requirements.get("requires_documentary_data") and not any(
            step["kind"] == "document_search" for step in steps
        ):
            issues.append("missing_document_search")
        if len(steps) > self.max_steps:
            issues.append("too_many_steps")
            steps = steps[:self.max_steps]

        return {
            "objective": str(plan.get("objective") or requirements.get("original_query") or ""),
            "steps": steps,
            "chart": requirements.get("chart"),
            "issues": list(dict.fromkeys(issues)),
            "valid": not issues,
        }

    @staticmethod
    def _valid_years(values):
        return [
            year for year in (values or [])
            if isinstance(year, int) and 1900 <= year <= 2100
        ]
