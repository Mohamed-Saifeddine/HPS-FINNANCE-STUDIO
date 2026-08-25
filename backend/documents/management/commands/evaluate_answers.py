"""Answer-accuracy evaluation: run the agent on benchmark questions and check the
final numeric answer against the ground-truth value.

This is the end-to-end quality metric (retrieval precision only tells us the
evidence was found; this tells us the agent actually produced the right number).

The matcher is scale-aware: agents routinely answer "683,7 millions de dirhams"
rather than the full 683 684 278, so we parse "million"/"milliard" scale words —
otherwise a correct-but-rounded answer would be scored wrong and we'd chase phantom
bugs. `--agent financial|multi` compares the financial specialist with the
production SmartRouter.
"""

import re

from django.core.management.base import BaseCommand

from documents.models import QABenchmark

SCALE_RE = re.compile(r"([\d][\d\s., ]*?)\s*(milliards?|millions?)", re.IGNORECASE)
RAW_RE = re.compile(r"\d[\d\s., ]*\d")


class Command(BaseCommand):
    help = "Measure end-to-end answer accuracy of the agent on the QA benchmark (sample)."

    def add_arguments(self, parser):
        parser.add_argument("--sample", type=int, default=10, help="Number of questions to test.")
        parser.add_argument("--tolerance", type=float, default=0.02, help="Relative tolerance (0.02 = 2 pct).")
        parser.add_argument(
            "--agent", choices=["financial", "multi"], default="multi",
            help="financial = spécialiste chiffré ; multi = SmartRouter de production.",
        )

    def handle(self, *args, **options):
        agent = self._build_agent(options["agent"])
        items = list(
            QABenchmark.objects.filter(
                category=QABenchmark.Category.QUANTITATIVE, expected_value__isnull=False
            ).order_by("source_year")[: options["sample"]]
        )
        self.stdout.write(self.style.HTTP_INFO(
            f"\n=== Answer accuracy [{options['agent']}] sur {len(items)} questions "
            f"(tolérance {options['tolerance']:.0%}) ===\n"
        ))

        correct = 0
        for item in items:
            answer = self._ask(agent, item.question)
            expected = float(item.expected_value)
            ok = self._matches(answer, expected, options["tolerance"])
            correct += ok
            mark = self.style.SUCCESS("✓") if ok else self.style.ERROR("✗")
            self.stdout.write(f"{mark} {item.question}")
            self.stdout.write(f"    attendu : {expected:,.0f}")
            self.stdout.write(f"    réponse : {answer[:130].strip()}\n")

        n = len(items)
        self.stdout.write(self.style.HTTP_INFO(
            f"\nAnswer accuracy : {correct}/{n} = {correct / n:.1%}" if n else "aucune question"
        ))

    def _build_agent(self, kind):
        if kind == "financial":
            from documents.services.agent.agents.specialists import build_financial_agent
            return build_financial_agent()
        from documents.services.agent.agents.supervisor import build_smart_router
        return build_smart_router()

    def _ask(self, agent, question):
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        return result["messages"][-1].content

    def _matches(self, answer, expected, tol):
        """True if any number in the answer (raw OR scaled) is within `tol` of expected."""
        if expected == 0:
            return False
        for value in self._candidates(answer):
            if abs(value - expected) / abs(expected) <= tol:
                return True
        return False

    def _candidates(self, answer):
        """All numeric values the answer might be asserting, raw and scale-adjusted."""
        values = []
        # "683,7 millions" / "1 204,3 millions" / "1,2 milliard" -> apply the scale word.
        for num, unit in SCALE_RE.findall(answer):
            n = self._to_float(num)
            if n is not None:
                values.append(n * (1e9 if "milliard" in unit.lower() else 1e6))
        # Full figures written out: "683 684 278", "1.204.347.601", "460 111 293,00".
        for raw in RAW_RE.findall(answer):
            n = self._raw_num(raw)
            if n is not None:
                values.append(n)
        return values

    @staticmethod
    def _raw_num(raw):
        """Parse a written-out figure. French: spaces/dots group thousands, a trailing
        comma is the decimal separator — so '460 111 293,00' is 460111293, not 46011129300."""
        raw = raw.strip()
        if "," in raw:
            intpart, _, dec = raw.rpartition(",")
            intpart = re.sub(r"[^\d]", "", intpart)
            dec = re.sub(r"[^\d]", "", dec)
            if intpart:
                return float(f"{intpart}.{dec}") if dec else float(intpart)
        digits = re.sub(r"[^\d]", "", raw)
        return float(digits) if digits else None

    @staticmethod
    def _to_float(num):
        """Parse a French-formatted number token: spaces = thousands, comma = decimal."""
        cleaned = num.strip().replace(" ", "").replace(" ", "").replace(",", ".")
        # Keep only the last dot as decimal separator if several (thousands dots).
        if cleaned.count(".") > 1:
            head, _, tail = cleaned.rpartition(".")
            cleaned = head.replace(".", "") + "." + tail
        try:
            return float(cleaned)
        except ValueError:
            return None
