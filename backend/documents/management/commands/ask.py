from django.core.management.base import BaseCommand

from documents.models import AgentInteraction, ToolCall
from documents.services.agent.agents.supervisor import MODEL, build_smart_router


class Command(BaseCommand):
    help = "Ask the production SmartRouter financial analyst."

    def add_arguments(self, parser):
        parser.add_argument("question", type=str)

    def handle(self, *args, **options):
        question = options["question"]
        agent = build_smart_router()

        self.stdout.write(self.style.HTTP_INFO(f'\nQuestion : {question}\n'))
        self.stdout.write("Réflexion de l'agent...\n")

        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        messages = result["messages"]

        # Persist the interaction and every tool call for auditability.
        interaction = AgentInteraction.objects.create(
            question=question, model_name=f"smart-router/{MODEL}"
        )
        step = 0
        for msg in messages:
            tool_calls = getattr(msg, "tool_calls", None) or []
            for tc in tool_calls:
                step += 1
                ToolCall.objects.create(
                    interaction=interaction,
                    tool_name=tc.get("name", ""),
                    tool_input=tc.get("args", {}),
                    step_order=step,
                )
                self.stdout.write(self.style.WARNING(
                    f"  [étape {step}] outil: {tc.get('name')} args={tc.get('args')}"
                ))

        final_answer = messages[-1].content
        interaction.final_answer = final_answer
        interaction.save(update_fields=["final_answer"])

        self.stdout.write(self.style.SUCCESS(f"\nRéponse :\n{final_answer}\n"))
        self.stdout.write(self.style.HTTP_INFO(
            f"(interaction #{interaction.id} — {step} appel(s) d'outil journalisé(s))"
        ))
