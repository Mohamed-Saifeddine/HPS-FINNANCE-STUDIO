from django.contrib import admin

from .models import (
    AgentInteraction, Document, FinancialMetric, QABenchmark, ScrapingLog, ToolCall,
)


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("year", "title", "document_type", "language", "status", "ingested_at")
    list_filter = ("document_type", "language", "status")
    search_fields = ("title", "sha256")


@admin.register(FinancialMetric)
class FinancialMetricAdmin(admin.ModelAdmin):
    list_display = ("document", "year", "metric_name", "value", "unit", "page_reference")
    list_filter = ("metric_name", "year")
    search_fields = ("document__title",)


@admin.register(ScrapingLog)
class ScrapingLogAdmin(admin.ModelAdmin):
    list_display = ("run_date", "new_documents_found", "status")
    list_filter = ("status",)


class ToolCallInline(admin.TabularInline):
    model = ToolCall
    extra = 0


@admin.register(AgentInteraction)
class AgentInteractionAdmin(admin.ModelAdmin):
    list_display = ("created_at", "question", "model_name")
    search_fields = ("question", "final_answer")
    inlines = [ToolCallInline]


@admin.register(ToolCall)
class ToolCallAdmin(admin.ModelAdmin):
    list_display = ("interaction", "step_order", "tool_name", "created_at")
    list_filter = ("tool_name",)


@admin.register(QABenchmark)
class QABenchmarkAdmin(admin.ModelAdmin):
    list_display = ("category", "question", "expected_answer", "source_year", "metric_name")
    list_filter = ("category", "metric_name", "source_year")
    search_fields = ("question", "expected_answer")
