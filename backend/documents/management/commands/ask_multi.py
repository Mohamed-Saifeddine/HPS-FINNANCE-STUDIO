"""Ask the supervisor multi-agent a question (Phase 6b).

Same contract as `ask` (single agent) but routed through the supervisor, which
delegates to the Financial / Document specialists and can chain a chart. The
supervisor's delegations are journaled as ToolCall rows for auditability.
"""

from django.core.management.base import BaseCommand

from documents.models import AgentInteraction, ToolCall
from documents.services.agent.agents.supervisor import MODEL, build_supervisor


class Command(BaseCommand):
    help = "Ask the supervisor multi-agent financial analyst a question (Phase 6b)."

    def add_arguments(self, parser):
        parser.add_argument("question", type=str)

    def handle(self, *args, **options):
        question = options["question"]
        supervisor = build_supervisor()

        self.stdout.write(self.style.HTTP_INFO(f"\nQuestion : {question}\n"))
        self.stdout.write("Le superviseur coordonne ses agents...\n")

        result = supervisor.invoke({"messages": [{"role": "user", "content": question}]})
        messages = result["messages"]

        interaction = AgentInteraction.objects.create(
            question=question, model_name=f"supervisor/{MODEL}"
        )
        step = 0
        for msg in messages:
            for tc in getattr(msg, "tool_calls", None) or []:
                step += 1
                ToolCall.objects.create(
                    interaction=interaction,
                    tool_name=tc.get("name", ""),
                    tool_input=tc.get("args", {}),
                    step_order=step,
                )
                self.stdout.write(self.style.WARNING(
                    f"  [étape {step}] délégation -> {tc.get('name')} : {tc.get('args')}"
                ))

        final_answer = messages[-1].content
        interaction.final_answer = final_answer
        interaction.save(update_fields=["final_answer"])

        self.stdout.write(self.style.SUCCESS(f"\nRéponse :\n{final_answer}\n"))
        self.stdout.write(self.style.HTTP_INFO(
            f"(interaction #{interaction.id} — {step} délégation(s) journalisée(s))"
        ))
