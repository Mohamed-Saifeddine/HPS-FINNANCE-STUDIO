"""Repair incomplete multi-hop plans from deterministic query requirements."""

from typing import Any

from documents.services.agent.plan_validator import PlanValidator


class PlanRepairer:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps
        self.validator = PlanValidator(max_steps=max_steps)

    def repair(self, plan: dict | None, requirements: dict[str, Any]) -> dict | None:
        validation = self.validator.validate(plan, requirements)
        existing = validation["steps"]
        years = requirements.get("years", [])
        repairs = list(validation["issues"])

        financial_by_metric = {
            step["metric"]: step for step in existing if step["kind"] == "financial_series"
        }
        mandatory = []
        for metric in requirements.get("metrics", []):
            step = financial_by_metric.get(metric)
            if step is None:
                step = {
                    "id": f"financial_{metric}",
                    "kind": "financial_series",
                    "metric": metric,
                    "years": years,
                }
            mandatory.append(step)

        if requirements.get("requires_market_data"):
            market = next((step for step in existing if step["kind"] == "market_snapshot"), None)
            mandatory.append(market or {"id": "market_1", "kind": "market_snapshot"})

        if requirements.get("requires_valuation"):
            valuation = next((step for step in existing if step["kind"] == "valuation"), None)
            mandatory.append(valuation or {"id": "valuation_1", "kind": "valuation"})

        documentary = [step for step in existing if step["kind"] == "document_search"]
        pure_financial_market_relation = (
            requirements.get("requires_market_data")
            and requirements.get("requires_financial_data")
            and not requirements.get("requires_documentary_data")
        )
        if pure_financial_market_relation:
            documentary = []
        if requirements.get("requires_documentary_data") and not documentary:
            documentary.append({
                "id": "document_1",
                "kind": "document_search",
                "query": requirements["original_query"],
                "years": years,
            })

        optional = documentary
        steps = self._unique_steps(mandatory + optional)[:self.max_steps]
        if not steps:
            return None
        return {
            "objective": validation["objective"],
            "steps": steps,
            "chart": requirements.get("chart"),
            "repairs": repairs,
        }

    @staticmethod
    def _unique_steps(steps):
        unique = []
        seen = set()
        used_ids = set()
        for index, original in enumerate(steps):
            if original is None:
                continue
            step = dict(original)
            signature = (
                step["kind"],
                step.get("metric"),
                step.get("query", "").lower(),
                tuple(step.get("years", [])),
            )
            if signature in seen:
                continue
            seen.add(signature)
            if step["id"] in used_ids:
                step["id"] = f"{step['kind']}_{index + 1}"
            used_ids.add(step["id"])
            unique.append(step)
        return unique


def repair_plan(plan: dict | None, requirements: dict[str, Any], max_steps: int = 6):
    return PlanRepairer(max_steps=max_steps).repair(plan, requirements)
